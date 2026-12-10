"""Unattended live loop. Runs the SAME HarmonicStrategy as the backtester.

Each poll:
  1. reconnect if needed, update equity in the kill switch (flatten on breach)
  2. feed-staleness check by WALL CLOCK (tick time not advancing -> no entries)
  3. time-stop open positions (risk-reducing actions are never blocked)
  4. on a newly CLOSED bar: generate signals, run pre-trade checks, send order
  5. write heartbeat for the external watchdog
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from trading.marketdata import TIMEFRAME_MINUTES
from trading.sizing import lots_for_risk
from trading.strategy import HarmonicStrategy, StrategyConfig, reward_risk

from .alerts import Alerter
from .journal import Journal
from .mt5_client import MT5Client, MT5Error
from .risk import KillSwitch
from .settings import LiveSettings

log = logging.getLogger(__name__)


class LiveGuardError(RuntimeError):
    pass


def _normalized(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=list)


def check_account_guard(is_demo: bool, settings: LiveSettings, gates_path: Path,
                        strategy_config: StrategyConfig | None = None) -> None:
    """Refuse real-money trading unless explicitly enabled AND holdout gates passed."""
    if is_demo:
        return
    if not settings.allow_live:
        raise LiveGuardError("Connected account is NOT a demo account and ALLOW_LIVE is not true. Refusing to trade.")
    if not gates_path.exists():
        raise LiveGuardError(f"ALLOW_LIVE=true but {gates_path} is missing. Run `python main.py backtest --holdout`.")
    gates = json.loads(gates_path.read_text(encoding="utf-8"))
    if not gates.get("passed"):
        raise LiveGuardError(f"Go-live gates FAILED in {gates_path}: {gates.get('checks')}. Refusing real money.")
    if gates.get("timeframe") != settings.timeframe:
        raise LiveGuardError("Go-live gates were evaluated on a different timeframe than BOT_TIMEFRAME.")
    if strategy_config is not None and "strategy" in gates and \
            _normalized(json.loads(_normalized(strategy_config.to_dict()))) != _normalized(gates["strategy"]):
        raise LiveGuardError("Live strategy parameters differ from the ones that passed the holdout gates.")


class LiveBot:
    def __init__(self, settings: LiveSettings, client: MT5Client, strategy_config: StrategyConfig | None = None,
                 dry_run: bool = False, alerter: Alerter | None = None) -> None:
        self.s = settings
        self.client = client
        self.dry_run = dry_run
        self.strategy = HarmonicStrategy(strategy_config or StrategyConfig(), timeframe=settings.timeframe)
        self.kill = KillSwitch(settings.state_dir / "risk_state.json", settings.daily_loss_limit,
                               settings.max_drawdown_limit)
        self.journal = Journal(settings.log_dir / "journal.jsonl")
        self.alerter = alerter or Alerter(settings.telegram_token, settings.telegram_chat_id, settings.discord_webhook)
        self.state_path = settings.state_dir / "bot_state.json"
        self.heartbeat_path = settings.state_dir / "heartbeat.json"
        self.bot_state = self._load_state()
        self._last_tick_time = None
        self._last_tick_wall = time.monotonic()
        self.spec = None
        self.value_per_unit = None

    # ------------------------------------------------------------------ state
    def _load_state(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {"last_bar_time": None}

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self.bot_state, indent=2, default=str), encoding="utf-8")

    def _heartbeat(self, status: str) -> None:
        self.heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
        self.heartbeat_path.write_text(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "status": status,
                                                   "dry_run": self.dry_run}), encoding="utf-8")

    # ---------------------------------------------------------------- startup
    def start(self) -> None:
        self.client.connect()
        self.client.resolve_symbol(self.s.symbol)
        check_account_guard(self.client.is_demo(), self.s, self.s.artifacts_dir / "go_live_gates.json",
                            self.strategy.config)
        self.spec, self.value_per_unit = self.client.spec()
        acct = self.client.account()
        open_pos = self.client.positions()
        self.journal.write("start", account=acct.login, server=acct.server, demo=self.client.is_demo(),
                           symbol=self.client.symbol, equity=acct.equity, open_positions=len(open_pos),
                           dry_run=self.dry_run, timeframe=self.s.timeframe)
        self.alerter.send("INFO", f"started on {acct.server} ({'demo' if self.client.is_demo() else 'LIVE'}), "
                                  f"equity {acct.equity:.2f}, dry_run={self.dry_run}", key="start")

    def run_forever(self, max_iterations: int | None = None) -> None:
        self.start()
        i = 0
        while max_iterations is None or i < max_iterations:
            i += 1
            try:
                status = self.step()
                self._heartbeat(status)
            except Exception as exc:
                log.exception("Loop error")
                self.journal.write("error", error=repr(exc))
                self.alerter.send("WARNING", f"loop error: {exc!r}", key="loop_error")
                self._heartbeat("error")
                try:
                    self.client.ensure_connected()
                except MT5Error as cexc:
                    self.alerter.send("CRITICAL", f"reconnect failed: {cexc}", key="reconnect")
            time.sleep(self.s.poll_seconds)

    # ------------------------------------------------------------------- step
    def _feed_ok(self, tick) -> bool:
        if tick is None:
            return False
        if tick.time != self._last_tick_time:
            self._last_tick_time = tick.time
            self._last_tick_wall = time.monotonic()
        return (time.monotonic() - self._last_tick_wall) <= self.s.stale_feed_seconds

    def _flatten(self, reason: str) -> None:
        for pos in self.client.positions():
            res = self.client.close_position(pos, comment="kill")
            self.journal.write("close", ticket=pos.ticket, reason=reason, ok=res.ok, retcode=res.retcode,
                               comment=res.comment)

    def step(self) -> str:
        self.client.ensure_connected()
        acct = self.client.account()
        tick = self.client.tick()
        server_day = datetime.fromtimestamp(tick.time, tz=timezone.utc).strftime("%Y-%m-%d") if tick else "unknown"

        event = self.kill.update(float(acct.equity), server_day)
        if event:
            self.journal.write("kill_switch", kind=event, reason=self.kill.state.reason, equity=acct.equity)
            self.alerter.send("HALT", f"kill switch ({event}): {self.kill.state.reason} - flattening", key=event)
            if not self.dry_run:
                self._flatten(event)

        feed_ok = self._feed_ok(tick)
        if not feed_ok:
            self.alerter.send("WARNING", "price feed stale - no new entries", key="stale_feed")

        # Time stop (risk-reducing, always allowed)
        tf_seconds = TIMEFRAME_MINUTES[self.s.timeframe] * 60
        positions = self.client.positions()
        for pos in positions:
            if tick and (tick.time - pos.time) > self.strategy.config.max_hold_bars * tf_seconds:
                if not self.dry_run:
                    res = self.client.close_position(pos, comment="time_stop")
                    self.journal.write("close", ticket=pos.ticket, reason="time_stop", ok=res.ok,
                                       retcode=res.retcode, comment=res.comment)

        bars = self.client.closed_bars(self.s.timeframe, self.s.lookback_bars)
        last_bar_time = str(bars["time"].iloc[-1])
        if last_bar_time == self.bot_state.get("last_bar_time"):
            return "idle"
        self.bot_state["last_bar_time"] = last_bar_time
        self._save_state()

        signal = self.strategy.latest_signal(bars)
        if signal is None:
            return "no_signal"
        sig = signal.to_dict()
        self.journal.write("signal", **sig)

        def skip(reason: str) -> str:
            self.journal.write("skip", reason=reason, signal_time=sig["signal_time"])
            log.info("Signal skipped: %s", reason)
            return f"skip:{reason}"

        if not feed_ok:
            return skip("stale_feed")
        allowed, why = self.kill.allow_entry()
        if not allowed:
            return skip(why)
        if self.client.positions():
            return skip("position_open")
        tick = self.client.tick()
        spread_pts = (tick.ask - tick.bid) / self.spec.point
        if spread_pts > self.s.max_spread_points:
            return skip(f"spread {spread_pts:.0f} > {self.s.max_spread_points:.0f} points")
        entry = tick.ask if signal.direction == "long" else tick.bid
        if reward_risk(signal.direction, entry, signal.stop_loss, signal.target) < self.strategy.config.min_rr:
            return skip("rr_below_min_at_market")
        lots = lots_for_risk(float(acct.equity), self.s.risk_per_trade, abs(entry - signal.stop_loss), self.spec,
                             price=entry, value_per_price_unit_per_lot=self.value_per_unit)
        if lots <= 0:
            return skip("below_min_lot")
        sl, tp = self.spec.round_price(signal.stop_loss), self.spec.round_price(signal.target)
        if self.dry_run:
            self.journal.write("dry_run_order", direction=signal.direction, lots=lots, price=entry, sl=sl, tp=tp)
            self.alerter.send("INFO", f"[dry-run] {signal.pattern} {signal.direction} {lots} lots @ {entry} "
                                      f"SL {sl} TP {tp}", key=f"dry{last_bar_time}")
            return "dry_run_order"
        res = self.client.market_order(signal.direction, lots, sl, tp, comment=f"hm_{signal.pattern}")
        self.journal.write("order", direction=signal.direction, lots=lots, price=entry, sl=sl, tp=tp, ok=res.ok,
                           retcode=res.retcode, comment=res.comment, ticket=res.ticket, fill_price=res.price)
        if res.ok:
            self.alerter.send("INFO", f"{signal.pattern} {signal.direction} {lots} lots filled @ {res.price} "
                                      f"SL {sl} TP {tp}", key=f"order{res.ticket}")
            return "order_sent"
        self.alerter.send("WARNING", f"order rejected: {res.retcode} {res.comment}", key="order_reject")
        return "order_rejected"
