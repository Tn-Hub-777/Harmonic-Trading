from __future__ import annotations

import pandas as pd

from trading.strategy import HarmonicStrategy, StrategyConfig

from ..config import HarmonicConfig
from ..schemas import TradingSignal
from ..simulation import compute_risk_reward

SIGNAL_COLUMNS = [
    "timestamp", "source", "timeframe", "direction", "confidence", "risk_reward", "entry", "stop_loss",
    "target_1", "target_2", "pattern", "raw_confidence", "d_price", "signal_index", "pivot_indices",
]


class HarmonicSignalDetector:
    """Wraps the causal trading.strategy.HarmonicStrategy for the research pipeline.

    Signals are timestamped at the CLOSE of the bar that confirmed the D pivot.
    ``reliability_lookup`` (detector feedback) is only applied when explicitly enabled,
    and must never come from the test period.
    """

    def __init__(self, config: HarmonicConfig, reliability_lookup: dict[str, dict[str, float]] | None = None) -> None:
        self.config = config
        self.reliability_lookup = reliability_lookup or {}

    def _calibrated_confidence(self, timeframe: str, pattern: str, raw_confidence: float) -> float:
        feedback = self.reliability_lookup.get(f"{timeframe}:{pattern}")
        if not feedback:
            return float(raw_confidence)
        win_rate = float(feedback.get("win_rate", 0.5))
        return max(0.0, min(raw_confidence * (0.6 + 0.8 * win_rate), 0.99))

    def detect(self, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for timeframe, frame in frames.items():
            strategy = HarmonicStrategy(StrategyConfig(patterns=tuple(self.config.patterns)), timeframe=timeframe)
            for sig in strategy.generate_signals(frame):
                signal = TradingSignal(
                    timestamp=sig.signal_time,
                    source="harmonic_rule_engine",
                    timeframe=timeframe,
                    direction=sig.direction,
                    confidence=self._calibrated_confidence(timeframe, sig.pattern, sig.confidence),
                    risk_reward=float(compute_risk_reward(sig.reference_price, sig.stop_loss, sig.tp1)),
                    entry=sig.reference_price,
                    stop_loss=sig.stop_loss,
                    target_1=sig.tp1,
                    target_2=sig.tp2,
                    metadata={
                        "pattern": sig.pattern,
                        "raw_confidence": sig.confidence,
                        "d_price": sig.d_price,
                        "signal_index": sig.bar_index,
                        "pivot_indices": "-".join(map(str, sig.pivot_indices)),
                    },
                )
                rows.append(signal.to_dict())
        if not rows:
            return pd.DataFrame(columns=SIGNAL_COLUMNS)
        return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
