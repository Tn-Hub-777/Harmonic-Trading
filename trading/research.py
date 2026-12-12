"""Backtest orchestration: dev/holdout split, cost stress, folds, sweep, gates."""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .backtest import Backtester, BacktestConfig, CostModel
from .audit import AuditLog
from .marketdata import DEFAULT_FILES, load_timeframe
from .report import TrialRegistry, deflated_sharpe, evaluate_gates, summarize
from .strategy import HarmonicStrategy, StrategyConfig

log = logging.getLogger(__name__)

HOLDOUT_FRACTION = 0.2


def split_dev_holdout(bars: pd.DataFrame, holdout_fraction: float = HOLDOUT_FRACTION):
    cut = int(len(bars) * (1 - holdout_fraction))
    return bars.iloc[:cut].reset_index(drop=True), bars.iloc[cut:].reset_index(drop=True)


class HoldoutReuseError(RuntimeError):
    pass


def file_fingerprint(path: Path) -> dict:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return {"file": Path(path).name, "bytes": Path(path).stat().st_size, "sha256": digest.hexdigest()}


def trial_key(timeframe: str, strat: StrategyConfig, bt: BacktestConfig, costs: CostModel,
              max_rows: int | None = None) -> str:
    payload = json.dumps({"tf": timeframe, "s": strat.to_dict(), "risk": bt.risk_per_trade,
                          "c": costs.to_dict(), "rows": max_rows}, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def _run(bars, timeframe, strat_cfg, bt_cfg, costs):
    strategy = HarmonicStrategy(strat_cfg, timeframe=timeframe)
    signals = strategy.generate_signals(bars)
    trades, info = Backtester(strategy, costs, bt_cfg).run(bars, signals)
    return trades, info, signals


def run_backtest(
    data_dir: Path,
    out_dir: Path,
    timeframe: str = "15m",
    strat_cfg: StrategyConfig | None = None,
    bt_cfg: BacktestConfig | None = None,
    costs: CostModel | None = None,
    dataset: str = "dev",
    max_rows: int | None = None,
    folds: int = 5,
    record_trial: bool = True,
    allow_holdout_reuse: bool = False,
    reason: str = "backtest run",
) -> dict:
    strat_cfg = strat_cfg or StrategyConfig()
    bt_cfg = bt_cfg or BacktestConfig()
    costs = costs or CostModel()
    bars_all = load_timeframe(data_dir, timeframe, max_rows=max_rows)
    dev, holdout = split_dev_holdout(bars_all)
    bars = holdout if dataset == "holdout" else dev
    registry = TrialRegistry(out_dir / "trials.jsonl")
    audit = AuditLog(out_dir / "research_audit.jsonl", actor="research")
    previous_uses = registry.holdout_uses()
    if dataset == "holdout" and previous_uses > 0:
        if not allow_holdout_reuse:
            audit.record("holdout_refused", f"holdout already evaluated {previous_uses} time(s)",
                         timeframe=timeframe, strategy=strat_cfg.to_dict())
            raise HoldoutReuseError(
                f"The holdout was already evaluated {previous_uses} time(s). Re-using it turns it into another "
                "dev set. Pass --allow-holdout-reuse to run anyway (the gates file will record the reuse and the "
                "live guard will refuse real money).")
        log.warning("Re-using the holdout (use #%d) - results are no longer unbiased.", previous_uses + 1)

    start, end = bars["time"].iloc[0], bars["time"].iloc[-1]
    trades, info, signals = _run(bars, timeframe, strat_cfg, bt_cfg, costs)
    summary = summarize(trades, bt_cfg.starting_equity, start, end)

    stress = {}
    for mult in (0.0, 2.0, 3.0):
        t_m, _, _ = _run(bars, timeframe, strat_cfg, bt_cfg, replace(costs, cost_multiplier=mult))
        s_m = summarize(t_m, bt_cfg.starting_equity, start, end)
        stress[f"{mult:g}x"] = {k: s_m[k] for k in ("trades", "net_pnl", "sharpe_annual", "profit_factor",
                                                    "max_drawdown", "expectancy_r")}
    stress["1x"] = {k: summary[k] for k in stress["0x"]}

    fold_rows = []
    if folds > 1 and not trades.empty:
        edges = pd.date_range(start, end, periods=folds + 1)
        for a, b in zip(edges[:-1], edges[1:]):
            ft = trades[(pd.to_datetime(trades.entry_time) >= a) & (pd.to_datetime(trades.entry_time) < b)]
            fs = summarize(ft, bt_cfg.starting_equity, a, b)
            fold_rows.append({"from": str(a.date()), "to": str(b.date()), "trades": fs["trades"],
                              "expectancy_r": fs["expectancy_r"], "sharpe_annual": fs["sharpe_annual"],
                              "profit_factor": fs["profit_factor"]})

    key = trial_key(timeframe, strat_cfg, bt_cfg, costs, max_rows)
    if record_trial:
        registry.record(key, {"timeframe": timeframe, **strat_cfg.to_dict()}, summary["sharpe_daily"],
                        "holdout" if dataset == "holdout" else "dev")
    n_trials, sr_var = registry.stats("dev")
    dsr = deflated_sharpe(summary["sharpe_daily"], summary["n_days"], summary["return_skew"],
                          summary["return_kurtosis"], n_trials, sr_var)
    pf_2x = stress["2x"]["profit_factor"]
    gates = evaluate_gates(summary, dsr, pf_2x if pf_2x == pf_2x else 0.0)

    report = {
        "dataset": dataset, "timeframe": timeframe, "trial_key": key,
        "strategy": strat_cfg.to_dict(), "costs": costs.to_dict(),
        "backtest": {"starting_equity": bt_cfg.starting_equity, "risk_per_trade": bt_cfg.risk_per_trade},
        "execution": info, "summary": summary, "cost_stress": stress, "folds": fold_rows,
        "overfitting": {"n_trials_dev": n_trials, "sharpe_var_across_trials": sr_var, "deflated_sharpe": dsr},
        "gates": gates,
        "data": file_fingerprint(Path(data_dir) / DEFAULT_FILES[timeframe]),
        "holdout_use_number": previous_uses + 1 if dataset == "holdout" else None,
        "max_rows": max_rows,
    }
    target = out_dir / f"backtest_{timeframe}_{dataset}"
    target.mkdir(parents=True, exist_ok=True)
    trades.to_csv(target / "trades.csv", index=False)
    pd.DataFrame([s.to_dict() for s in signals]).to_csv(target / "signals.csv", index=False)
    (target / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    report_sha = hashlib.sha256((target / "report.json").read_bytes()).hexdigest()
    if dataset == "holdout":
        gates_payload = {"timeframe": timeframe, "trial_key": key, "strategy": strat_cfg.to_dict(),
                         "holdout_use_number": previous_uses + 1, "data": report["data"],
                         "report_sha256": report_sha, **gates}
        if max_rows:
            gates_payload["passed"] = False
            gates_payload["note"] = "holdout evaluated on a truncated dataset (--max-rows) - not valid for go-live"
        gates_path = out_dir / "go_live_gates.json"
        if gates_path.exists():  # keep the previous verdict for rollback/audit
            gates_path.replace(out_dir / f"go_live_gates.{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json")
        gates_path.write_text(json.dumps(gates_payload, indent=2, default=str), encoding="utf-8")
    audit.record("backtest", reason, dataset=dataset, timeframe=timeframe, trial_key=key,
                 strategy=strat_cfg.to_dict(), costs=costs.to_dict(), data=report["data"], max_rows=max_rows,
                 trades=summary["trades"], sharpe_annual=summary["sharpe_annual"], net_pnl=summary["net_pnl"],
                 gates_passed=gates["passed"], report_sha256=report_sha,
                 holdout_use_number=report["holdout_use_number"])
    return report


def run_sweep(data_dir: Path, out_dir: Path, timeframe: str, grid: dict[str, list], base: StrategyConfig,
              bt_cfg: BacktestConfig, costs: CostModel, max_rows: int | None = None) -> pd.DataFrame:
    """ml4t sensitivity-analysis: every combo is recorded as a trial; look for plateaus, not peaks."""
    bars, _ = split_dev_holdout(load_timeframe(data_dir, timeframe, max_rows=max_rows))
    registry = TrialRegistry(out_dir / "trials.jsonl")
    start, end = bars["time"].iloc[0], bars["time"].iloc[-1]
    audit = AuditLog(out_dir / "research_audit.jsonl", actor="research")
    rows = []
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        cfg = replace(base, **dict(zip(keys, values)))
        trades, _, _ = _run(bars, timeframe, cfg, bt_cfg, costs)
        s = summarize(trades, bt_cfg.starting_equity, start, end)
        registry.record(trial_key(timeframe, cfg, bt_cfg, costs, max_rows), {"timeframe": timeframe, **cfg.to_dict()},
                        s["sharpe_daily"], "dev")
        rows.append({**dict(zip(keys, values)), "trades": s["trades"], "expectancy_r": s["expectancy_r"],
                     "sharpe_annual": s["sharpe_annual"], "profit_factor": s["profit_factor"],
                     "max_drawdown": s["max_drawdown"]})
    frame = pd.DataFrame(rows)
    target = out_dir / f"sweep_{timeframe}.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False)
    audit.record("sweep", "parameter sensitivity sweep on dev data", timeframe=timeframe, grid=grid,
                 combos=len(frame), robustness=float((frame["sharpe_annual"] > 0).mean()) if len(frame) else 0.0,
                 data=file_fingerprint(Path(data_dir) / DEFAULT_FILES[timeframe]))
    return frame
