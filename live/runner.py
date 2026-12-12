"""Unattended live loop. Runs the SAME HarmonicStrategy as the backtester.

Every decision is written to the hash-chained audit log with a reason
(``logs/audit.jsonl``; verify with ``python main.py audit-verify``).

Each poll:
  1. reconnect if needed; update equity in the kill switch (flatten on breach)
  2. reconcile broker positions with our records (audit broker-side SL/TP exits,
     adopt unknown positions with our magic number)
  3. protect: any of our positions without a stop loss gets one, or is closed
  4. feed checks: tick time advancing (wall clock) and last closed bar fresh
  5. time-stop open positions (risk-reducing actions are never blocked)
  6. on a newly CLOSED bar: generate signals, run every pre-trade check, broker
     order_check, send, then VERIFY the position exists with SL/TP - otherwise
     roll it back (close) and alert
  7. write heartbeat for the external watchdog

Rollback layers: kill switch flatten, post-trade verification rollback, SL
protection, crash-safe state with backups, state snapshot at every start,
``main.py flatten`` and ``main.py state-restore``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from trading.audit import AuditLog, make_redactor
from trading.instance_lock import InstanceLock
from trading.marketdata import TIMEFRAME_MINUTES
from trading.sizing import lots_for_risk
from trading.statestore import load_json, save_json, snapshot_dir
from trading.strategy import HarmonicStrategy, StrategyConfig, reward_risk

from .alerts import Alerter
from .mt5_client import MT5Client, MT5Error
from .risk import KillSwitch
from .settings import LiveSettings

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]


class LiveGuardError(RuntimeError):
    """Configuration/safety refusal that needs a human - the supervisor must not restart blindly."""


def _normalized(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=list)


def code_fingerprint() -> dict:
    """Which code is running: git commit + dirty flag + hash of the trading source files."""
    info = {"git_commit": None, "git_dirty": None}
    try:
        info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                            text=True, timeout=10).stdout.strip() or None
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "harmonic", "trading", "live", "main.py"],
                               cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        info["git_dirty"] = bool(dirty)
    except (OSError, subprocess.SubprocessError):
        pass
    digest = hashlib.sha256()
    for folder in ("harmonic", "trading", "live"):
        for f in sorted((ROOT / folder).glob("*.py")):
            digest.update(f.name.encode())
            digest.update(f.read_bytes())
    digest.update((ROOT / "main.py").read_bytes())
    info["source_sha256"] = digest.hexdigest()
    return info


def check_account_guard(is_demo: bool, settings: LiveSettings, gates_path: Path,
                        strategy_config: StrategyConfig | None = None) -> str:
    """Refuse real-money trading unless explicitly enabled AND holdout gates passed. Returns the reason allowed."""
    if is_demo:
        return "demo account"
    if not settings.allow_live:
        raise LiveGuardError("Connected account is NOT a demo account and ALLOW_LIVE is not true. Refusing to trade.")
    if not gates_path.exists():
        raise LiveGuardError(f"ALLOW_LIVE=true but {gates_path} is missing. Run `python main.py backtest --holdout`.")
    gates = json.loads(gates_path.read_text(encoding="utf-8"))
    if not gates.get("passed"):
        raise LiveGuardError(f"Go-live gates FAILED in {gates_path}: {gates.get('checks')}. Refusing real money.")
    if gates.get("timeframe") != settings.timeframe:
        raise LiveGuardError("Go-live gates were evaluated on a different timeframe than BOT_TIMEFRAME.")
    if int(gates.get("holdout_use_number", 1)) != 1:
        raise LiveGuardError("Go-live gates come from a REUSED holdout (evaluated more than once) - not unbiased.")
    if strategy_config is not None and "strategy" in gates and \
            _normalized(json.loads(_normalized(strategy_config.to_dict()))) != _normalized(gates["strategy"]):
        raise LiveGuardError("Live strategy parameters differ from the ones that passed the holdout gates.")
    return f"real account allowed: ALLOW_LIVE=true and holdout gates passed ({gates.get('trial_key')})"


class LiveBot:
    def __init__(self, settings: LiveSettings, client: MT5Client, strategy_config: StrategyConfig | None = None,
                 dry_run: bool = False, alerter: Alerter | None = None) -> None:
        self.s = settings
        if dry_run and settings.state_subdir == "state":
            settings.state_subdir = "state/dry_run"   # dry runs never touch live risk state
        self.client = client
        self.dry_run = dry_run
        self.strategy = HarmonicStrategy(strategy_config or StrategyConfig(), timeframe=settings.timeframe)
        self.kill = KillSwitch(settings.state_dir / "risk_state.json", settings.daily_loss_limit,
                               settings.max_drawdown_limit)
        redact = make_redactor(settings.secrets())
        audit_name = "audit_dry_run.jsonl" if dry_run else "audit.jsonl"
        self.audit = AuditLog(settings.log_dir / audit_name, actor="live_bot", redact=redact)
        self.alerter = alerter or Alerter(settings.telegram_token, settings.telegram_chat_id, settings.discord_webhook)
        self.state_path = settings.state_dir / "bot_state.json"
        self.heartbeat_path = settings.state_dir / "heartbeat.json"
        self.lock = InstanceLock(settings.state_dir / "bot.lock")
        self.bot_state = self._load_state()
        self._last_tick_time = None
        self._last_tick_wall = time.monotonic()
        self.spec = None
        self.value_per_unit = None
        if self.kill.load_source not in ("main", "missing"):
            self.audit.record("state_recovered", f"risk state loaded from {self.kill.load_source}"
                              + (" - FAILING CLOSED (latched)" if self.kill.state.latched else ""),
                              state=state_dict(self.kill))

    # ------------------------------------------------------------------ state
    def _load_state(self) -> dict:
        raw, source = load_json(self.state_path)
        if raw is None:
            if source == "corrupt":
                self.audit.record("state_recovered", "bot_state unreadable incl. backups - starting fresh; "
                                  "positions will be re-adopted from the broker")
            return {"last_bar_time": None, "open_tickets": {}}
        if source != "main":
            self.audit.record("state_recovered", f"bot_state loaded from backup {source}")
        raw.setdefault("open_tickets", {})
        return raw

    def _save_state(self) -> None:
        save_json(self.state_path, self.bot_state)

    def _heartbeat(self, status: str) -> None:
        save_json(self.heartbeat_path, {"ts": datetime.now(timezone.utc).isoformat(), "status": status,
                                        "dry_run": self.dry_run}, backups=0)

    # ---------------------------------------------------------------- startup
    def start(self) -> None:
        self.lock.acquire()
        snap = snapshot_dir(self.s.state_dir, label="start")
        self.client.connect()
        self.client.resolve_symbol(self.s.symbol)
        is_demo = self.client.is_demo()
        try:
            guard_reason = check_account_guard(is_demo, self.s, self.s.artifacts_dir / "go_live_gates.json",
                                               self.strategy.config)
        except LiveGuardError as exc:
            self.audit.record("start_refused", str(exc), demo=is_demo, settings=self.s.public_dict())
            self.alerter.send("CRITICAL", f"start refused: {exc}", key="guard")
            raise
        self.spec, self.value_per_unit = self.client.spec()
        acct = self.client.account()
        self.audit.record(
            "start", guard_reason, account=acct.login, server=acct.server, demo=is_demo,
            symbol=self.client.symbol, equity=acct.equity, dry_run=self.dry_run,
            settings=self.s.public_dict(), strategy=self.strategy.config.to_dict(), spec=vars_safe(self.spec),
            value_per_price_unit_per_lot=self.value_per_unit, code=code_fingerprint(),
            kill_switch=state_dict(self.kill), state_snapshot=str(snap) if snap else None,
        )
        self._reconcile(adopt_reason="present at startup")
        self.alerter.send("INFO", f"started on {acct.server} ({'demo' if is_demo else 'LIVE'}), "
                                  f"equity {acct.equity:.2f}, dry_run={self.dry_run}", key="start")

    def stop(self, reason: str) -> None:
        self.audit.record("stop", reason)
        self.lock.release()

    def run_forever(self, max_iterations: int | None = None) -> None:
        self.start()
        i = 0
        try:
            while max_iterations is None or i < max_iterations:
                i += 1
                try:
                    status = self.step()
                    self._heartbeat(status)
                except Exception as exc:
                    log.exception("Loop error")
                    self.audit.record("error", f"unhandled exception in poll loop: {exc!r}")
                    self.alerter.send("WARNING", f"loop error: {exc!r}", key="loop_error")
                    self._heartbeat("error")
                    try:
                        self.client.ensure_connected()
                    except MT5Error as cexc:
                        self.audit.record("reconnect_failed", str(cexc))
                        self.alerter.send("CRITICAL", f"reconnect failed: {cexc}", key="reconnect")
                time.sleep(self.s.poll_seconds)
        except KeyboardInterrupt:
            self.stop("stopped by operator (Ctrl+C)")
            return
        self.stop(f"completed {i} iterations")

    # ------------------------------------------------------------- reconcile
    def _reconcile(self, adopt_reason: str = "found at broker") -> list:
        positions = self.client.positions()
        live = {str(p.ticket): p for p in positions}
        known = self.bot_state["open_tickets"]
        changed = False
        for ticket in list(known):
            if ticket not in live:
                deals = self.client.closing_deals(int(ticket))
                detail = [{"price": getattr(d, "price", None), "profit": getattr(d, "profit", None),
                           "reason": getattr(d, "reason", None), "comment": getattr(d, "comment", "")}
                          for d in deals]
                self.audit.record("position_closed", "position no longer open at broker "
                                  "(SL/TP hit, closed by bot, or closed manually)",
                                  ticket=int(ticket), opened=known[ticket], closing_deals=detail)
                del known[ticket]
                changed = True
        for ticket, p in live.items():
            if ticket not in known:
                known[ticket] = {"direction": "long" if p.type == 0 else "short", "volume": p.volume,
                                 "sl": getattr(p, "sl", 0.0), "tp": getattr(p, "tp", 0.0), "adopted": True}
                self.audit.record("position_adopted", adopt_reason, ticket=int(ticket), position=known[ticket])
                changed = True
        if changed:
            self._save_state()
        return positions

    def _protect(self, positions: list) -> None:
        """Rollback layer: never hold a position without a stop loss."""
        for p in positions:
            if getattr(p, "sl", 1.0):
                continue
            intended = self.bot_state["open_tickets"].get(str(p.ticket), {})
            sl, tp = intended.get("sl") or 0.0, intended.get("tp") or getattr(p, "tp", 0.0)
            if self.dry_run:
                continue
            if sl:
                res = self.client.modify_sltp(p, sl, tp)
                self.audit.record("protect_set_sl", "position found without stop loss - restoring intended SL",
                                  ticket=p.ticket, sl=sl, tp=tp, ok=res.ok, retcode=res.retcode, comment=res.comment)
                if res.ok:
                    continue
            res = self.client.close_position(p, comment="no_sl_rollback")
            self.audit.record("rollback_close", "position has no stop loss and one could not be set - closing it",
                              ticket=p.ticket, ok=res.ok, retcode=res.retcode, comment=res.comment)
            self.alerter.send("CRITICAL", f"position {p.ticket} had no SL; closed (ok={res.ok})", key=f"nosl{p.ticket}")

    def _flatten(self, reason: str) -> None:
        for pos in self.client.positions():
            res = self.client.close_position(pos, comment="kill")
            self.audit.record("close", reason, ticket=pos.ticket, ok=res.ok, retcode=res.retcode, comment=res.comment)
            if not res.ok:
                self.alerter.send("CRITICAL", f"FAILED to close {pos.ticket} during {reason}: {res.comment}",
                                  key=f"flatfail{pos.ticket}")

    # ------------------------------------------------------------------- step
    def _feed_ok(self, tick) -> bool:
        if tick is None:
            return False
        if tick.time != self._last_tick_time:
            self._last_tick_time = tick.time
            self._last_tick_wall = time.monotonic()
        return (time.monotonic() - self._last_tick_wall) <= self.s.stale_feed_seconds

    def step(self) -> str:
        self.client.ensure_connected()
        acct = self.client.account()
        tick = self.client.tick()
        server_day = datetime.fromtimestamp(tick.time, tz=timezone.utc).strftime("%Y-%m-%d") if tick else None

        event = self.kill.update(float(acct.equity), server_day)
        if event:
            self.audit.record("kill_switch", f"{event}: {self.kill.state.reason}", equity=acct.equity,
                              state=state_dict(self.kill), action="flatten" if not self.dry_run else "none (dry run)")
            self.alerter.send("HALT", f"kill switch ({event}): {self.kill.state.reason} - flattening", key=event)
            if not self.dry_run:
                self._flatten(f"kill switch {event}: {self.kill.state.reason}")

        positions = self._reconcile()
        self._protect(positions)

        feed_ok = self._feed_ok(tick)
        if not feed_ok:
            self.alerter.send("WARNING", "price feed stale - no new entries", key="stale_feed")

        tf_seconds = TIMEFRAME_MINUTES[self.s.timeframe] * 60
        for pos in positions:
            age = (tick.time - pos.time) if tick else 0
            if age > self.strategy.config.max_hold_bars * tf_seconds and not self.dry_run:
                res = self.client.close_position(pos, comment="time_stop")
                self.audit.record("close", f"time stop: open {age / 3600:.1f}h > max_hold_bars "
                                  f"{self.strategy.config.max_hold_bars} x {self.s.timeframe}",
                                  ticket=pos.ticket, ok=res.ok, retcode=res.retcode, comment=res.comment)

        bars = self.client.closed_bars(self.s.timeframe, self.s.lookback_bars)
        last_bar_time = str(bars["time"].iloc[-1])
        if last_bar_time == self.bot_state.get("last_bar_time"):
            return "idle"
        # Mark the bar processed BEFORE acting: a crash mid-way can miss one signal but can
        # never send the same order twice.
        self.bot_state["last_bar_time"] = last_bar_time
        self._save_state()

        signal = self.strategy.latest_signal(bars)
        if signal is None:
            return "no_signal"
        sig = signal.to_dict()
        checks: dict[str, object] = {}

        def decide(decision: str, reason: str, **extra) -> str:
            self.audit.record("decision", reason, decision=decision, bar=last_bar_time, signal=sig,
                              checks=checks, equity=acct.equity, **extra)
            log.info("Signal %s: %s", decision, reason)
            return decision if decision != "skip" else f"skip:{reason}"

        checks["feed_fresh"] = feed_ok
        if not feed_ok:
            return decide("skip", "stale_feed")
        bar_age = (tick.time - bars["close_time"].iloc[-1].timestamp()) if tick else 0
        checks["bar_age_seconds"] = bar_age
        if bar_age > 2 * tf_seconds + 60:
            return decide("skip", "last closed bar is stale versus the tick clock")
        allowed, why = self.kill.allow_entry()
        checks["kill_switch"] = allowed or why
        if not allowed:
            return decide("skip", why)
        trade_ok, trade_why = self.client.trading_allowed()
        checks["trading_allowed"] = trade_ok or trade_why
        if not trade_ok and not self.dry_run:
            return decide("skip", trade_why)
        open_now = self.client.positions()
        checks["open_positions"] = len(open_now)
        if open_now:
            return decide("skip", "position_open")
        tick = self.client.tick()
        spread_pts = (tick.ask - tick.bid) / self.spec.point
        checks["spread_points"] = round(spread_pts, 1)
        if spread_pts > self.s.max_spread_points:
            return decide("skip", f"spread {spread_pts:.0f} > {self.s.max_spread_points:.0f} points")
        entry = tick.ask if signal.direction == "long" else tick.bid
        rr = reward_risk(signal.direction, entry, signal.stop_loss, signal.target)
        checks["rr_at_market"] = round(rr, 3)
        if rr < self.strategy.config.min_rr:
            return decide("skip", "rr_below_min_at_market")
        stop_dist = abs(entry - signal.stop_loss)
        min_stop = self.client.min_stop_distance()
        checks["stop_distance"], checks["broker_min_stop"] = round(stop_dist, 2), min_stop
        if stop_dist <= min_stop or abs(signal.target - entry) <= min_stop:
            return decide("skip", "stop or target inside the broker's minimum stop distance")
        lots = lots_for_risk(float(acct.equity), self.s.risk_per_trade, stop_dist, self.spec,
                             price=entry, value_per_price_unit_per_lot=self.value_per_unit)
        checks["lots"] = lots
        if lots <= 0:
            return decide("skip", "below_min_lot")
        sl, tp = self.spec.round_price(signal.stop_loss), self.spec.round_price(signal.target)
        request = self.client.build_market_request(signal.direction, lots, sl, tp, comment=f"hm_{signal.pattern}")
        sizing = {"risk_per_trade": self.s.risk_per_trade, "risk_amount": round(stop_dist * lots *
                  (self.value_per_unit or self.spec.contract_size), 2)}
        if self.dry_run:
            self.alerter.send("INFO", f"[dry-run] {signal.pattern} {signal.direction} {lots} lots @ {entry} "
                                      f"SL {sl} TP {tp}", key=f"dry{last_bar_time}")
            return decide("dry_run_order", "all checks passed (dry run - nothing sent)", request=request,
                          sizing=sizing)
        check_ok, check_msg = self.client.check_request(request)
        checks["broker_order_check"] = check_msg
        if not check_ok:
            return decide("skip", f"broker order_check rejected: {check_msg}")

        self.audit.record("order_submit", "all pre-trade checks passed", bar=last_bar_time, signal=sig,
                          checks=checks, request=request, sizing=sizing)
        res = self.client.send_request(request)
        self.audit.record("order_result", "broker response to order_send", ok=res.ok, retcode=res.retcode,
                          comment=res.comment, ticket=res.ticket, fill_price=res.price, volume=res.volume)
        if not res.ok:
            self.alerter.send("WARNING", f"order rejected: {res.retcode} {res.comment}", key="order_reject")
            return "order_rejected"
        return self._verify_fill(signal, request, res)

    def _verify_fill(self, signal, request: dict, res) -> str:
        """Post-trade verification; roll back anything that is not exactly what we intended."""
        mine = self.client.positions()
        pos = next((p for p in mine if p.ticket == res.ticket), None) or (mine[0] if len(mine) == 1 else None)
        if pos is None:
            self.audit.record("verify_failed", "order reported done but no matching position found at broker",
                              ticket=res.ticket)
            self.alerter.send("CRITICAL", f"order {res.ticket} filled but position not found - check MT5",
                              key=f"verify{res.ticket}")
            return "verify_failed"
        self.bot_state["open_tickets"][str(pos.ticket)] = {
            "direction": signal.direction, "volume": pos.volume, "sl": request["sl"], "tp": request["tp"],
            "pattern": signal.pattern, "signal_time": str(signal.signal_time), "fill_price": res.price,
        }
        self._save_state()
        problems = []
        if not getattr(pos, "sl", 0.0):
            problems.append("missing stop loss")
        if pos.volume > request["volume"] + 1e-9:
            problems.append(f"volume {pos.volume} > requested {request['volume']}")
        if problems:
            fix = self.client.modify_sltp(pos, request["sl"], request["tp"]) if pos.volume <= request["volume"] \
                else None
            if fix is not None and fix.ok:
                self.audit.record("verify_fixed", "; ".join(problems) + " - SL/TP re-applied", ticket=pos.ticket)
            else:
                close = self.client.close_position(pos, comment="verify_rollback")
                self.audit.record("rollback_close", "post-trade verification failed: " + "; ".join(problems),
                                  ticket=pos.ticket, ok=close.ok, retcode=close.retcode, comment=close.comment)
                self.alerter.send("CRITICAL", f"rolled back {pos.ticket}: {'; '.join(problems)}",
                                  key=f"rb{pos.ticket}")
                return "rolled_back"
        self.audit.record("order_verified", "position open at broker with intended SL/TP", ticket=pos.ticket,
                          volume=pos.volume, sl=getattr(pos, "sl", None), tp=getattr(pos, "tp", None))
        self.alerter.send("INFO", f"{signal.pattern} {signal.direction} {pos.volume} lots @ {res.price} "
                                  f"SL {request['sl']} TP {request['tp']}", key=f"order{pos.ticket}")
        return "order_sent"


def vars_safe(obj) -> dict:
    try:
        from dataclasses import asdict
        return asdict(obj)
    except TypeError:
        return {}


def state_dict(kill: KillSwitch) -> dict:
    from dataclasses import asdict
    return asdict(kill.state)
