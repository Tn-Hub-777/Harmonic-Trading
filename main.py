"""Harmonic XAUUSD bot - command line entry point.

    python main.py backtest  [--timeframe 15m] [--holdout]   honest backtest + report + gates
    python main.py sweep     [--timeframe 15m]               parameter sensitivity grid (dev data only)
    python main.py scan      [--timeframe 15m]               list detected patterns to CSV
    python main.py live      [--dry-run]                     run the MT5 bot (demo unless gated)
    python main.py status                                    kill switch + heartbeat + last journal rows
    python main.py reset-kill --reason "..."                 clear a latched kill switch (prompts for the code)
    python main.py flatten --reason "..." --yes              EMERGENCY: close every bot position now
    python main.py audit-verify                              check the audit logs' hash chains
    python main.py state-snapshots                           list state rollback points
    python main.py state-restore <name> --reason "..."       roll bot state back to a snapshot
    python main.py watchdog                                  external heartbeat monitor

Exit code 2 = refused for a safety/configuration reason (the supervisor will not auto-restart).
    python main.py research  [...]                           legacy NN/bandit research pipeline (opt-in)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _strategy_args(p: argparse.ArgumentParser, timeframe_default: str | None = "15m") -> None:
    p.add_argument("--timeframe", default=timeframe_default, choices=["5m", "15m", "1h"])
    p.add_argument("--swing-window", type=int)
    p.add_argument("--tolerance", type=float, help="relative Fibonacci tolerance, e.g. 0.05")
    p.add_argument("--stop-atr", type=float)
    p.add_argument("--target", choices=["tp1", "tp2"])
    p.add_argument("--min-rr", type=float)
    p.add_argument("--max-hold-bars", type=int)
    p.add_argument("--max-rows", type=int, help="only use the last N bars (faster iteration)")


def _strategy_config(args):
    from trading.strategy import StrategyConfig
    cfg = StrategyConfig()
    mapping = {"swing_window": "swing_window", "tolerance": "ratio_tolerance", "stop_atr": "stop_atr_mult",
               "target": "target", "min_rr": "min_rr", "max_hold_bars": "max_hold_bars"}
    overrides = {field: getattr(args, arg) for arg, field in mapping.items() if getattr(args, arg, None) is not None}
    return replace(cfg, **overrides)


def _bt_and_costs(args):
    from trading.backtest import BacktestConfig, CostModel
    bt = BacktestConfig(starting_equity=args.equity, risk_per_trade=args.risk)
    costs = CostModel(commission_per_lot=args.commission, slippage_points=args.slippage)
    return bt, costs


def cmd_backtest(args) -> int:
    from trading.research import HoldoutReuseError, run_backtest
    bt, costs = _bt_and_costs(args)
    try:
        report = run_backtest(ROOT / "data", ROOT / "artifacts", args.timeframe, _strategy_config(args), bt, costs,
                              dataset="holdout" if args.holdout else "dev", max_rows=args.max_rows,
                              allow_holdout_reuse=args.allow_holdout_reuse, reason=args.reason)
    except HoldoutReuseError as exc:
        print(f"REFUSED: {exc}")
        return 2
    s = report["summary"]
    print(json.dumps({k: report[k] for k in ("dataset", "timeframe", "execution", "cost_stress", "folds",
                                             "overfitting", "gates")}, indent=2, default=str))
    print(f"\nNet P&L {s['net_pnl']:+.2f} on {s['starting_equity']:.0f} | trades {s['trades']} | "
          f"win {s.get('win_rate', 0):.1%} | PF {s.get('profit_factor', 0)} | Sharpe {s['sharpe_annual']} | "
          f"MaxDD {s['max_drawdown']:.1%} | gates {'PASSED' if report['gates']['passed'] else 'FAILED'}")
    print(f"Report: artifacts/backtest_{args.timeframe}_{report['dataset']}/report.json")
    return 0


def cmd_sweep(args) -> int:
    from trading.research import run_sweep
    bt, costs = _bt_and_costs(args)
    grid = {"swing_window": [3, 5, 8], "ratio_tolerance": [0.03, 0.05, 0.08],
            "stop_atr_mult": [0.5, 1.0, 1.5], "target": ["tp1", "tp2"]}
    frame = run_sweep(ROOT / "data", ROOT / "artifacts", args.timeframe, grid, _strategy_config(args), bt, costs,
                      max_rows=args.max_rows)
    robust = float((frame["sharpe_annual"] > 0).mean()) if len(frame) else 0.0
    print(frame.sort_values("sharpe_annual", ascending=False).to_string(index=False))
    print(f"\nRobustness (share of combos with Sharpe > 0): {robust:.0%}  (ml4t: <50% fragile, target >60%)")
    print(f"Saved artifacts/sweep_{args.timeframe}.csv. Every combo was recorded as a trial for the Deflated Sharpe.")
    return 0


def cmd_scan(args) -> int:
    import pandas as pd
    from trading.marketdata import load_timeframe
    from trading.strategy import HarmonicStrategy
    bars = load_timeframe(ROOT / "data", args.timeframe, max_rows=args.max_rows)
    signals = HarmonicStrategy(_strategy_config(args), timeframe=args.timeframe).generate_signals(bars)
    out = ROOT / "artifacts" / f"patterns_{args.timeframe}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([s.to_dict() for s in signals]).to_csv(out, index=False)
    print(f"{len(signals)} patterns -> {out}")
    return 0


def _settings_or_exit():
    from live.settings import SettingsError, load_settings
    try:
        settings = load_settings(ROOT)
        settings.validate()
    except SettingsError as exc:
        print(f"REFUSED: {exc}")
        return None
    return settings


def cmd_live(args) -> int:
    from live.journal import setup_logging
    from live.mt5_client import MT5Client
    from live.runner import LiveBot, LiveGuardError
    from trading.audit import make_redactor
    from trading.instance_lock import InstanceLockError
    settings = _settings_or_exit()
    if settings is None:
        return 2
    if args.timeframe:
        settings.timeframe = args.timeframe
    setup_logging(settings.log_dir, "bot", redact=make_redactor(settings.secrets()))
    if settings.login is None:
        logging.warning("MT5_LOGIN not set - attaching to whatever account the open MT5 terminal is logged into.")
    client = MT5Client(settings.login, settings.password, settings.server, settings.terminal_path,
                       magic=settings.magic, deviation_points=settings.deviation_points)
    strat = _strategy_config(args)
    try:
        LiveBot(settings, client, strategy_config=strat, dry_run=args.dry_run).run_forever(args.iterations)
    except (LiveGuardError, InstanceLockError) as exc:
        logging.error("REFUSED: %s", exc)
        return 2
    return 0


def cmd_status(args) -> int:
    from live.settings import load_settings
    from live.watchdog import heartbeat_age_seconds
    s = load_settings(ROOT)
    risk = s.state_dir / "risk_state.json"
    print("Kill switch:", risk.read_text(encoding="utf-8") if risk.exists() else "no state yet")
    age = heartbeat_age_seconds(s.state_dir / "heartbeat.json")
    print("Heartbeat age:", "none" if age is None else f"{age:.0f}s")
    from trading.audit import AuditLog
    audit_path = s.log_dir / "audit.jsonl"
    if audit_path.exists():
        print("Last audit records:")
        for rec in AuditLog(audit_path, "status").tail(10):
            print(f"  #{rec['seq']} {rec['ts']} {rec['event']}: {rec['reason']}")
    return 0


def _operator_audit(s):
    from trading.audit import AuditLog, make_redactor
    return AuditLog(s.log_dir / "audit.jsonl", actor="operator", redact=make_redactor(s.secrets()))


def cmd_reset_kill(args) -> int:
    import getpass
    from dataclasses import asdict
    from live.risk import KillSwitch
    from live.settings import load_settings
    s = load_settings(ROOT)
    ks = KillSwitch(s.state_dir / "risk_state.json", s.daily_loss_limit, s.max_drawdown_limit)
    before = asdict(ks.state)
    code = args.code if args.code is not None else getpass.getpass("KILL_RESET_CODE: ")
    audit = _operator_audit(s)
    if ks.reset(code, s.kill_reset_code, args.equity):
        audit.record("kill_reset", args.reason, before=before, after=asdict(ks.state), equity=args.equity)
        print("Kill switch reset. Peak equity re-based to " + (str(args.equity) if args.equity else
              "the next equity reading") + ".")
        return 0
    audit.record("kill_reset_refused", "wrong or missing reset code", attempted_reason=args.reason)
    print("Reset refused: wrong code, or KILL_RESET_CODE is not set in .env.")
    return 1


def cmd_flatten(args) -> int:
    from live.mt5_client import MT5Client
    from live.settings import load_settings
    if not args.yes:
        print("Refusing without --yes: this closes every position opened by the bot (magic number) at market.")
        return 2
    s = load_settings(ROOT)
    audit = _operator_audit(s)
    client = MT5Client(s.login, s.password, s.server, s.terminal_path, magic=s.magic,
                       deviation_points=s.deviation_points)
    client.connect()
    client.resolve_symbol(s.symbol)
    positions = client.positions()
    audit.record("flatten_requested", args.reason, positions=[int(p.ticket) for p in positions])
    failures = 0
    for p in positions:
        res = client.close_position(p, comment="operator_flatten")
        audit.record("close", f"operator flatten: {args.reason}", ticket=int(p.ticket), ok=res.ok,
                     retcode=res.retcode, comment=res.comment)
        failures += 0 if res.ok else 1
        print(f"ticket {p.ticket}: {'closed' if res.ok else 'FAILED ' + res.comment}")
    client.shutdown()
    print(f"{len(positions) - failures}/{len(positions)} positions closed.")
    return 1 if failures else 0


def cmd_audit_verify(args) -> int:
    from trading.audit import verify_audit_log
    files = [Path(args.file)] if args.file else sorted((ROOT / "logs").glob("audit*.jsonl")) + \
        sorted((ROOT / "artifacts").glob("*audit*.jsonl"))
    bad = 0
    for f in files:
        ok, n, msg = verify_audit_log(f)
        bad += 0 if ok else 1
        print(f"{'OK  ' if ok else 'FAIL'} {f.relative_to(ROOT) if f.is_relative_to(ROOT) else f}: {msg}")
    if not files:
        print("No audit logs found yet.")
    return 1 if bad else 0


def cmd_state_snapshots(args) -> int:
    from live.settings import load_settings
    from trading.statestore import list_snapshots
    s = load_settings(ROOT)
    snaps = list_snapshots(s.state_dir)
    for snap in snaps:
        print(snap.name, "->", ", ".join(sorted(p.name for p in snap.glob("*.json"))))
    if not snaps:
        print("No snapshots yet (one is taken every time the bot starts).")
    return 0


def cmd_state_restore(args) -> int:
    from live.settings import load_settings
    from trading.instance_lock import InstanceLock, InstanceLockError
    from trading.statestore import restore_snapshot
    s = load_settings(ROOT)
    try:
        with InstanceLock(s.state_dir / "bot.lock"):
            restored = restore_snapshot(s.state_dir, args.name)
    except InstanceLockError:
        print("REFUSED: stop the bot before restoring state.")
        return 2
    except FileNotFoundError as exc:
        print(f"REFUSED: {exc}")
        return 2
    _operator_audit(s).record("state_restore", args.reason, snapshot=args.name, files=restored)
    print(f"Restored {restored} from {args.name} (previous state saved as a pre_restore snapshot).")
    return 0


def cmd_watchdog(args) -> int:
    from live.alerts import Alerter
    from live.journal import setup_logging
    from live.settings import load_settings
    from live.watchdog import run_watchdog
    s = load_settings(ROOT)
    setup_logging(s.log_dir, "watchdog")
    from trading.audit import AuditLog, make_redactor
    run_watchdog(s.state_dir / "heartbeat.json", Alerter(s.telegram_token, s.telegram_chat_id, s.discord_webhook),
                 max_age_seconds=args.max_age,
                 audit=AuditLog(s.log_dir / "audit_watchdog.jsonl", "watchdog", make_redactor(s.secrets())))
    return 0


def cmd_research(argv: list[str]) -> int:
    from adaptive_trading.cli import main as research_main
    return research_main(argv)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    for name, func, help_ in [("backtest", cmd_backtest, "honest backtest"), ("sweep", cmd_sweep, "sensitivity grid")]:
        p = sub.add_parser(name, help=help_)
        _strategy_args(p)
        p.add_argument("--equity", type=float, default=1000.0)
        p.add_argument("--risk", type=float, default=0.005, help="fraction of equity risked per trade")
        p.add_argument("--commission", type=float, default=0.0, help="USD per lot round turn")
        p.add_argument("--slippage", type=float, default=5.0, help="points per fill")
        if name == "backtest":
            p.add_argument("--holdout", action="store_true",
                           help="evaluate the untouched last 20%% of data ONCE and write go_live_gates.json")
            p.add_argument("--allow-holdout-reuse", action="store_true",
                           help="run the holdout again anyway (recorded; live guard will refuse real money)")
            p.add_argument("--reason", default="backtest run", help="why you are running this (audit log)")
        p.set_defaults(func=func)

    p = sub.add_parser("scan", help="detect patterns and save to CSV")
    _strategy_args(p)
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("live", help="run the MT5 bot")
    _strategy_args(p, timeframe_default=None)  # default: BOT_TIMEFRAME from .env
    p.add_argument("--dry-run", action="store_true", help="never send orders, only log what would be done")
    p.add_argument("--iterations", type=int, help="stop after N polls (testing)")
    p.set_defaults(func=cmd_live)

    sub.add_parser("status", help="show kill switch, heartbeat and journal").set_defaults(func=cmd_status)

    p = sub.add_parser("reset-kill", help="clear a latched kill switch")
    p.add_argument("--code", help="reset code (omit to be prompted - keeps it out of shell history)")
    p.add_argument("--reason", required=True, help="why it is safe to resume (audit log)")
    p.add_argument("--equity", type=float, help="re-base peak equity to this value")
    p.set_defaults(func=cmd_reset_kill)

    p = sub.add_parser("flatten", help="EMERGENCY: close all bot positions")
    p.add_argument("--reason", required=True)
    p.add_argument("--yes", action="store_true", help="confirm")
    p.set_defaults(func=cmd_flatten)

    p = sub.add_parser("audit-verify", help="verify audit log hash chains")
    p.add_argument("--file")
    p.set_defaults(func=cmd_audit_verify)

    sub.add_parser("state-snapshots", help="list state rollback points").set_defaults(func=cmd_state_snapshots)

    p = sub.add_parser("state-restore", help="restore bot state from a snapshot (bot must be stopped)")
    p.add_argument("name")
    p.add_argument("--reason", required=True)
    p.set_defaults(func=cmd_state_restore)

    p = sub.add_parser("watchdog", help="alert if the bot stops heart-beating")
    p.add_argument("--max-age", type=float, default=300.0)
    p.set_defaults(func=cmd_watchdog)

    sub.add_parser("research", help="legacy NN/bandit research pipeline (pass --help after it)", add_help=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "research":
        return cmd_research(argv[1:])
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
