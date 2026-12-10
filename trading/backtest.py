"""Event-driven backtester for HarmonicStrategy (ml4t run-backtest / cost-model).

Execution rules
* Signal known at the close of bar t -> market order filled at the OPEN of bar t+1.
* Charts are BID. Longs buy at ask = bid + spread; shorts sell at bid.
  Long exits trigger on bid; short exits trigger on ask (bid + spread).
* Stop and target hit in the same bar -> the stop is assumed first (conservative).
* A bar that gaps through the stop fills at the bar open (worse than the stop).
* Time stop after ``max_hold_bars`` bars -> exit at that bar's close.
* One position at a time; signals arriving while in a trade are ignored.
* Costs: per-bar spread (MT5 ``spread`` column, fallback default), slippage,
  commission per lot round turn, swap per lot per server-midnight rollover
  (triple on Wednesday). ``cost_multiplier`` scales all of them for stress tests.
* Size: lots from equity x risk%, floored to the volume step; trades below the
  minimum lot are skipped and counted, never rounded up.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .instrument import XAUUSD, InstrumentSpec
from .sizing import lots_for_risk
from .strategy import HarmonicStrategy, Signal, reward_risk


@dataclass(slots=True)
class CostModel:
    default_spread_points: float = 25.0   # used when the bar has no spread value
    min_spread_points: float = 5.0        # floor: exported spreads of 0 are not realistic
    slippage_points: float = 5.0          # per fill (entry and exit)
    commission_per_lot: float = 0.0       # USD per lot, round turn (ECN accounts ~ 5-7)
    swap_long_per_lot: float = -40.0      # USD per lot per night (gold longs pay heavily)
    swap_short_per_lot: float = 10.0      # USD per lot per night
    cost_multiplier: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class BacktestConfig:
    starting_equity: float = 1000.0
    risk_per_trade: float = 0.005
    max_margin_fraction: float = 0.5
    max_hold_bars: int | None = None      # default: strategy config value


@dataclass(slots=True)
class Trade:
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    timeframe: str
    pattern: str
    direction: str
    confidence: float
    lots: float
    entry: float
    exit: float
    stop_loss: float
    target: float
    status: str
    bars_held: int
    nights: int
    gross_pnl: float
    spread_cost: float
    slippage_cost: float
    commission: float
    swap: float
    net_pnl: float
    risk_amount: float
    r_multiple: float
    equity_after: float

    def to_dict(self) -> dict:
        return asdict(self)


def _rollovers(entry_time: pd.Timestamp, exit_time: pd.Timestamp) -> int:
    """Server-midnight crossings; Wednesday rollover charges 3 nights (weekend)."""
    if exit_time.normalize() <= entry_time.normalize():
        return 0
    days = pd.date_range(entry_time.normalize() + pd.Timedelta(days=1), exit_time.normalize(), freq="D")
    # Rollover at 00:00 Thursday server time charges Wednesday's triple swap.
    return int(sum(3 if d.day_of_week == 3 else (0 if d.day_of_week in (5, 6) else 1) for d in days))


class Backtester:
    def __init__(
        self,
        strategy: HarmonicStrategy,
        costs: CostModel | None = None,
        config: BacktestConfig | None = None,
        spec: InstrumentSpec = XAUUSD,
    ) -> None:
        self.strategy = strategy
        self.costs = costs or CostModel()
        self.config = config or BacktestConfig()
        self.spec = spec

    def _spread_price(self, raw_points: float) -> float:
        c = self.costs
        pts = c.default_spread_points if not np.isfinite(raw_points) else max(raw_points, c.min_spread_points)
        return pts * self.spec.point * c.cost_multiplier

    def run(self, bars: pd.DataFrame, signals: list[Signal] | None = None) -> tuple[pd.DataFrame, dict]:
        bars = bars.reset_index(drop=True)
        if signals is None:
            signals = self.strategy.generate_signals(bars)
        o = bars["open"].to_numpy(float)
        h = bars["high"].to_numpy(float)
        l = bars["low"].to_numpy(float)
        c = bars["close"].to_numpy(float)
        spread_pts = bars["spread"].to_numpy(float) if "spread" in bars.columns else np.full(len(bars), np.nan)
        times = pd.to_datetime(bars["time"])
        n = len(bars)

        cm, cfg, spec = self.costs, self.config, self.spec
        slip = cm.slippage_points * spec.point * cm.cost_multiplier
        max_hold = cfg.max_hold_bars or self.strategy.config.max_hold_bars
        equity = cfg.starting_equity
        trades: list[Trade] = []
        skipped = {"in_position": 0, "below_min_lot": 0, "rr_at_fill": 0, "end_of_data": 0}
        busy_until = -1

        for sig in signals:
            t = sig.bar_index
            if t <= busy_until:
                skipped["in_position"] += 1
                continue
            e = t + 1
            if e >= n:
                skipped["end_of_data"] += 1
                continue
            long = sig.direction == "long"
            entry_spread = self._spread_price(spread_pts[e])
            entry = (o[e] + entry_spread + slip) if long else (o[e] - slip)
            if reward_risk(sig.direction, entry, sig.stop_loss, sig.target) < self.strategy.config.min_rr:
                skipped["rr_at_fill"] += 1
                continue
            stop_dist = abs(entry - sig.stop_loss)
            lots = lots_for_risk(equity, cfg.risk_per_trade, stop_dist, spec, price=entry,
                                 max_margin_fraction=cfg.max_margin_fraction)
            if lots <= 0:
                skipped["below_min_lot"] += 1
                continue

            exit_price, status, k = np.nan, "timeout", e
            last = min(e + max_hold - 1, n - 1)
            for k in range(e, last + 1):
                sp = self._spread_price(spread_pts[k])
                # Exit side prices for this bar
                if long:
                    bar_open, bar_low, bar_high = o[k], l[k], h[k]                 # bid
                    stop_hit = bar_low <= sig.stop_loss
                    tgt_hit = bar_high >= sig.target
                else:
                    bar_open, bar_low, bar_high = o[k] + sp, l[k] + sp, h[k] + sp  # ask
                    stop_hit = bar_high >= sig.stop_loss
                    tgt_hit = bar_low <= sig.target
                if k > e:  # gap through levels at the open of a later bar
                    if (long and bar_open <= sig.stop_loss) or (not long and bar_open >= sig.stop_loss):
                        exit_price, status = bar_open, "sl_gap"
                        break
                if stop_hit:
                    exit_price, status = sig.stop_loss, "sl"
                    break
                if tgt_hit:
                    exit_price, status = sig.target, "tp"
                    break
            if status == "timeout":
                k = last
                exit_price = c[k] if long else c[k] + self._spread_price(spread_pts[k])
                if k < e + max_hold - 1:
                    status = "end_of_data"
            exit_fill = exit_price - slip if long else exit_price + slip

            units = lots * spec.contract_size
            net_price_pnl = ((exit_fill - entry) if long else (entry - exit_fill)) * units
            # Spread is paid on the ask side: at entry for longs, at exit for shorts.
            spread_cost = (entry_spread if long else self._spread_price(spread_pts[k])) * units
            slippage_cost = 2 * slip * units
            nights = _rollovers(times.iloc[e], times.iloc[k])
            swap = nights * lots * (cm.swap_long_per_lot if long else cm.swap_short_per_lot)
            if swap < 0:
                swap *= cm.cost_multiplier
            commission = cm.commission_per_lot * lots * cm.cost_multiplier
            net = net_price_pnl + swap - commission
            gross = net + spread_cost + slippage_cost + commission - swap
            risk_amount = stop_dist * units
            equity += net
            trades.append(
                Trade(
                    signal_time=sig.signal_time, entry_time=times.iloc[e], exit_time=times.iloc[k],
                    timeframe=sig.timeframe, pattern=sig.pattern, direction=sig.direction,
                    confidence=sig.confidence, lots=lots, entry=entry, exit=exit_fill,
                    stop_loss=sig.stop_loss, target=sig.target, status=status, bars_held=k - e + 1,
                    nights=nights, gross_pnl=gross,
                    spread_cost=spread_cost, slippage_cost=slippage_cost, commission=commission,
                    swap=swap, net_pnl=net, risk_amount=risk_amount,
                    r_multiple=net / risk_amount if risk_amount > 0 else 0.0, equity_after=equity,
                )
            )
            busy_until = k
            if equity <= 0:
                break

        frame = pd.DataFrame([t.to_dict() for t in trades])
        info = {"signals": len(signals), "trades": len(trades), "skipped": skipped,
                "first_bar": str(times.iloc[0]) if n else None, "last_bar": str(times.iloc[-1]) if n else None,
                "bars": n}
        return frame, info
