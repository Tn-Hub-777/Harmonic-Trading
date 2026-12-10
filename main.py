"""Harmonic XAUUSD bot - command line entry point.

    python main.py backtest  [--timeframe 15m] [--holdout]   honest backtest + report + gates
    python main.py sweep     [--timeframe 15m]               parameter sensitivity grid (dev data only)
    python main.py scan      [--timeframe 15m]               list detected patterns to CSV
    python main.py live      [--dry-run]                     run the MT5 bot (demo unless gated)
    python main.py status                                    kill switch + heartbeat + last journal rows
    python main.py reset-kill --code <KILL_RESET_CODE>       clear a latched kill switch
    python main.py watchdog                                  external heartbeat monitor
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
    from trading.research import run_backtest
    bt, costs = _bt_and_costs(args)
    report = run_backtest(ROOT / "data", ROOT / "artifacts", args.timeframe, _strategy_config(args), bt, costs,
                          dataset="holdout" if args.holdout else "dev", max_rows=args.max_rows)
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


def cmd_live(args) -> int:
    from live.journal import setup_logging
    from live.mt5_client import MT5Client
    from live.runner import LiveBot
    from live.settings import load_settings
    settings = load_settings(ROOT)
    if args.timeframe:
        settings.timeframe = args.timeframe
    setup_logging(settings.log_dir, "bot")
    if settings.login is None:
        logging.warning("MT5_LOGIN not set - attaching to whatever account the open MT5 terminal is logged into.")
    client = MT5Client(settings.login, settings.password, settings.server, settings.terminal_path,
                       magic=settings.magic, deviation_points=settings.deviation_points)
    strat = _strategy_config(args)
    LiveBot(settings, client, strategy_config=strat, dry_run=args.dry_run).run_forever(args.iterations)
    return 0


def cmd_status(args) -> int:
    from live.settings import load_settings
    from live.watchdog import heartbeat_age_seconds
    s = load_settings(ROOT)
    risk = s.state_dir / "risk_state.json"
    print("Kill switch:", risk.read_text(encoding="utf-8") if risk.exists() else "no state yet")
    age = heartbeat_age_seconds(s.state_dir / "heartbeat.json")
    print("Heartbeat age:", "none" if age is None else f"{age:.0f}s")
    journal = s.log_dir / "journal.jsonl"
    if journal.exists():
        print("Last journal entries:")
        for line in journal.read_text(encoding="utf-8").splitlines()[-10:]:
            print("  ", line)
    return 0


def cmd_reset_kill(args) -> int:
    from live.risk import KillSwitch
    from live.settings import load_settings
    s = load_settings(ROOT)
    ks = KillSwitch(s.state_dir / "risk_state.json", s.daily_loss_limit, s.max_drawdown_limit)
    if ks.reset(args.code, s.kill_reset_code, args.equity):
        print("Kill switch reset. Peak equity re-based" + (f" to {args.equity}" if args.equity else "") + ".")
        return 0
    print("Reset refused: wrong code, or KILL_RESET_CODE is not set in .env.")
    return 1


def cmd_watchdog(args) -> int:
    from live.alerts import Alerter
    from live.journal import setup_logging
    from live.settings import load_settings
    from live.watchdog import run_watchdog
    s = load_settings(ROOT)
    setup_logging(s.log_dir, "watchdog")
    run_watchdog(s.state_dir / "heartbeat.json", Alerter(s.telegram_token, s.telegram_chat_id, s.discord_webhook),
                 max_age_seconds=args.max_age)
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
    p.add_argument("--code", required=True)
    p.add_argument("--equity", type=float, help="re-base peak equity to this value")
    p.set_defaults(func=cmd_reset_kill)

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
