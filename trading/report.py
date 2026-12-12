"""Tearsheet metrics, Deflated Sharpe Ratio, trial registry and go-live gates.

ml4t tearsheet / risk-metrics / deflated-sharpe / backtest-overfitting /
transaction-costs. Sharpe is computed on DAILY equity returns over every
weekday in the test window (flat days included) and annualised with sqrt(260):
gold trades ~260 days a year, not 252.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 260
EULER_GAMMA = 0.5772156649015329
_N = NormalDist()

GATES = {
    "min_trades": 100,
    "min_net_sharpe": 0.5,
    "max_drawdown": 0.20,
    "min_dsr": 0.95,
    "min_cost_safety_margin": 2.0,
    "min_profit_factor_at_2x_costs": 1.0,
}


def daily_returns(trades: pd.DataFrame, starting_equity: float, start, end) -> pd.Series:
    days = pd.bdate_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize())
    if len(days) == 0:
        return pd.Series(dtype=float)
    if trades.empty:
        return pd.Series(0.0, index=days)
    pnl = trades.groupby(pd.to_datetime(trades["exit_time"]).dt.normalize())["net_pnl"].sum()
    pnl = pnl.reindex(days, fill_value=0.0)
    equity = starting_equity + pnl.cumsum()
    prev = equity.shift(1).fillna(starting_equity)
    return (pnl / prev.replace(0, np.nan)).fillna(0.0)


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    return float(((peak - equity) / peak).max())


def deflated_sharpe(sr: float, n_obs: int, skew: float, kurt: float, n_trials: int, sr_var_trials: float) -> float:
    """Bailey & Lopez de Prado DSR on PER-PERIOD (daily) Sharpe. Returns a probability."""
    if n_obs < 3 or not np.isfinite(sr):
        return 0.0
    n_trials = max(int(n_trials), 1)
    if n_trials > 1 and sr_var_trials > 0:
        sd = math.sqrt(sr_var_trials)
        sr0 = sd * ((1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / n_trials)
                    + EULER_GAMMA * _N.inv_cdf(1 - 1 / (n_trials * math.e)))
    else:
        sr0 = 0.0
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    if denom <= 0:
        return 0.0
    z = (sr - sr0) * math.sqrt(n_obs - 1) / math.sqrt(denom)
    return float(_N.cdf(z))


def summarize(trades: pd.DataFrame, starting_equity: float, start, end) -> dict:
    rets = daily_returns(trades, starting_equity, start, end)
    sd = float(rets.std(ddof=1)) if len(rets) > 1 else 0.0
    sr_daily = float(rets.mean() / sd) if sd > 0 else 0.0
    downside = rets[rets < 0]
    dsd = float(np.sqrt((downside**2).mean())) if len(downside) else 0.0
    equity = starting_equity + (trades["net_pnl"].cumsum() if not trades.empty else pd.Series([0.0]))
    equity = pd.concat([pd.Series([starting_equity]), equity], ignore_index=True)
    years = max((pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25, 1e-9)
    final = float(equity.iloc[-1])
    cagr = (final / starting_equity) ** (1 / years) - 1 if final > 0 else -1.0
    mdd = max_drawdown(equity)

    out = {
        "trades": int(len(trades)),
        "start": str(start), "end": str(end), "years": round(years, 2),
        "starting_equity": starting_equity, "ending_equity": round(final, 2),
        "net_pnl": round(final - starting_equity, 2),
        "cagr": round(cagr, 4),
        "sharpe_daily": round(sr_daily, 5),
        "sharpe_annual": round(sr_daily * math.sqrt(PERIODS_PER_YEAR), 3),
        "sortino_annual": round(float(rets.mean() / dsd * math.sqrt(PERIODS_PER_YEAR)), 3) if dsd > 0 else 0.0,
        "max_drawdown": round(mdd, 4),
        "calmar": round(cagr / mdd, 3) if mdd > 0 else 0.0,
        "return_skew": round(float(rets.skew()), 3) if len(rets) > 2 else 0.0,
        "return_kurtosis": round(float(rets.kurt()) + 3.0, 3) if len(rets) > 3 else 3.0,
        "n_days": int(len(rets)),
    }
    if trades.empty:
        out.update({"win_rate": 0.0, "profit_factor": 0.0, "expectancy_r": 0.0, "expectancy_usd": 0.0,
                    "gross_pnl": 0.0, "total_costs": 0.0, "cost_safety_margin": 0.0})
        return out
    wins, losses = trades.loc[trades.net_pnl > 0, "net_pnl"], trades.loc[trades.net_pnl < 0, "net_pnl"]
    costs = trades["spread_cost"] + trades["slippage_cost"] + trades["commission"] - trades["swap"].clip(upper=0)
    gross = float(trades["gross_pnl"].sum())
    out.update({
        "win_rate": round(float((trades.net_pnl > 0).mean()), 4),
        # No losing trade: report a large finite number so the JSON stays standards-compliant.
        "profit_factor": round(float(wins.sum() / -losses.sum()), 3) if len(losses) else 999.0,
        "expectancy_r": round(float(trades["r_multiple"].mean()), 4),
        "expectancy_usd": round(float(trades["net_pnl"].mean()), 4),
        "avg_bars_held": round(float(trades["bars_held"].mean()), 1),
        "gross_pnl": round(gross, 2),
        "total_costs": round(float(costs.sum()), 2),
        # ml4t transaction-costs: gross edge / round-trip cost. <1.5 likely unprofitable, >=2.5 comfortable.
        "cost_safety_margin": round(gross / float(costs.sum()), 3) if costs.sum() > 0 else 0.0,
        "by_status": trades["status"].value_counts().to_dict(),
        "by_pattern": trades.groupby("pattern")["r_multiple"].agg(["count", "mean"]).round(3).to_dict("index"),
        "by_year": trades.groupby(pd.to_datetime(trades["exit_time"]).dt.year)["net_pnl"].agg(["count", "sum"])
                         .round(2).to_dict("index"),
    })
    return out


# --------------------------------------------------------------------- trials
class TrialRegistry:
    """Every configuration ever backtested counts as a trial (ml4t backtest-overfitting)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def record(self, key: str, params: dict, sharpe_daily: float, dataset: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {"ts": datetime.now(timezone.utc).isoformat(), "key": key, "dataset": dataset,
               "params": params, "sharpe_daily": sharpe_daily}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")

    def load(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue  # a torn line from a crash must not hide every other trial
        return rows

    def stats(self, dataset: str = "dev") -> tuple[int, float]:
        latest: dict[str, float] = {}
        for row in self.load():
            if row.get("dataset") == dataset:
                latest[row["key"]] = row["sharpe_daily"]
        vals = np.array(list(latest.values()), dtype=float)
        return max(len(vals), 1), float(vals.var(ddof=1)) if len(vals) > 1 else 0.0

    def holdout_uses(self) -> int:
        return sum(1 for row in self.load() if row.get("dataset") == "holdout")


def evaluate_gates(summary: dict, dsr: float, pf_2x: float) -> dict:
    checks = {
        "min_trades": summary["trades"] >= GATES["min_trades"],
        "min_net_sharpe": summary["sharpe_annual"] >= GATES["min_net_sharpe"],
        "max_drawdown": summary["max_drawdown"] <= GATES["max_drawdown"],
        "min_dsr": dsr >= GATES["min_dsr"],
        "min_cost_safety_margin": summary.get("cost_safety_margin", 0.0) >= GATES["min_cost_safety_margin"],
        "min_profit_factor_at_2x_costs": pf_2x >= GATES["min_profit_factor_at_2x_costs"],
    }
    return {"thresholds": GATES, "checks": checks, "passed": all(checks.values())}
