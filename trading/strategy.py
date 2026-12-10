"""The ONE strategy class used by both the backtester and the live bot
(ml4t live-trading: "identical Strategy class for backtest and live").

``generate_signals(bars)`` only uses information available at the close of each
signal's bar. A signal on bar t is acted on at the open of bar t+1.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from harmonic.config import DEFAULT_PATTERNS
from harmonic.pattern_engine import HarmonicEngine
from harmonic.risk_manager import compute_levels

from .indicators import wilder_atr


@dataclass(slots=True)
class StrategyConfig:
    patterns: tuple[str, ...] = DEFAULT_PATTERNS
    swing_window: int = 3
    ratio_tolerance: float = 0.05
    atr_period: int = 14
    stop_atr_mult: float = 1.0
    tp1_ratio: float = 0.382
    tp2_ratio: float = 0.618
    target: str = "tp2"                # which level the trade exits at: tp1 | tp2
    min_rr: float = 1.0                # reward/risk from the reference price, re-checked at fill
    min_confidence: float = 0.0
    max_hold_bars: int = 96            # time stop, in bars of the signal timeframe
    allowed_utc_hours: tuple[int, ...] = tuple(range(24))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class Signal:
    timeframe: str
    pattern: str
    direction: str              # long | short
    confidence: float
    bar_index: int              # bar at whose CLOSE the signal is known
    signal_time: pd.Timestamp   # server close time of that bar
    reference_price: float      # close of the signal bar
    d_price: float
    stop_loss: float
    tp1: float
    tp2: float
    target: float
    atr: float
    pivot_indices: tuple[int, ...] = field(default_factory=tuple)
    prz_low: float = np.nan
    prz_high: float = np.nan

    def to_dict(self) -> dict:
        d = asdict(self)
        d["pivot_indices"] = "-".join(map(str, self.pivot_indices))
        return d


def reward_risk(direction: str, entry: float, stop: float, target: float) -> float:
    risk = (entry - stop) if direction == "long" else (stop - entry)
    reward = (target - entry) if direction == "long" else (entry - target)
    if risk <= 0:
        return -np.inf
    return reward / risk


class HarmonicStrategy:
    def __init__(self, config: StrategyConfig | None = None, timeframe: str = "15m") -> None:
        self.config = config or StrategyConfig()
        self.timeframe = timeframe
        self.engine = HarmonicEngine(
            self.config.patterns, swing_window=self.config.swing_window, ratio_tolerance=self.config.ratio_tolerance
        )

    def generate_signals(self, bars: pd.DataFrame) -> list[Signal]:
        cfg = self.config
        bars = bars.reset_index(drop=True)
        atr = wilder_atr(bars, cfg.atr_period).to_numpy()
        closes = bars["close"].to_numpy(dtype=float)
        close_times = bars["close_time"] if "close_time" in bars.columns else bars["time"]
        utc_hours = bars["time_utc"].dt.hour.to_numpy() if "time_utc" in bars.columns else None
        allowed_hours = set(cfg.allowed_utc_hours)

        signals: list[Signal] = []
        for p in self.engine.detect(bars):
            i = int(p["confirmed_index"])
            if i >= len(bars) or not np.isfinite(atr[i]) or atr[i] <= 0:
                continue
            if p["confidence"] < cfg.min_confidence:
                continue
            if utc_hours is not None and int(utc_hours[i]) not in allowed_hours:
                continue
            levels = compute_levels(
                p["prices"], p["direction"], float(atr[i]), cfg.stop_atr_mult, cfg.tp1_ratio, cfg.tp2_ratio
            )
            target = levels[cfg.target]
            ref = float(closes[i])
            # Geometry guard: target must be on the profit side, stop on the loss side.
            if reward_risk(p["direction"], ref, levels["stop_loss"], target) < cfg.min_rr:
                continue
            signals.append(
                Signal(
                    timeframe=self.timeframe,
                    pattern=p["pattern"],
                    direction=p["direction"],
                    confidence=float(p["confidence"]),
                    bar_index=i,
                    signal_time=pd.Timestamp(close_times.iloc[i]),
                    reference_price=ref,
                    d_price=float(p["D_price"]),
                    stop_loss=levels["stop_loss"],
                    tp1=levels["tp1"],
                    tp2=levels["tp2"],
                    target=target,
                    atr=float(atr[i]),
                    pivot_indices=tuple(int(x) for x in p["pivot_indices"]),
                    prz_low=p["PRZ"]["prz_low"],
                    prz_high=p["PRZ"]["prz_high"],
                )
            )
        signals.sort(key=lambda s: s.bar_index)
        return signals

    def latest_signal(self, bars: pd.DataFrame) -> Signal | None:
        """Signal confirmed on the most recent CLOSED bar (live use)."""
        last = len(bars) - 1
        fresh = [s for s in self.generate_signals(bars) if s.bar_index == last]
        if not fresh:
            return None
        return max(fresh, key=lambda s: s.confidence)
