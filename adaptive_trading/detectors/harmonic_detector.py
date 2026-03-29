from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from harmonic.swing_detector import detect_swings

from ..config import HarmonicConfig
from ..schemas import TradingSignal
from ..simulation import compute_risk_reward

EPSILON = 1e-9

PATTERN_SPECS: dict[str, dict[str, tuple[float, float]]] = {
    "gartley": {
        "ab": (0.618, 0.618),
        "bc": (0.382, 0.886),
        "cd": (1.27, 1.618),
        "xd": (0.786, 0.786),
    },
    "bat": {
        "ab": (0.382, 0.5),
        "bc": (0.382, 0.886),
        "cd": (1.618, 2.618),
        "xd": (0.886, 0.886),
    },
    "butterfly": {
        "ab": (0.786, 0.786),
        "bc": (0.382, 0.886),
        "cd": (1.618, 2.24),
        "xd": (1.27, 1.618),
    },
    "crab": {
        "ab": (0.382, 0.618),
        "bc": (0.382, 0.886),
        "cd": (2.24, 3.618),
        "xd": (1.618, 1.618),
    },
}


@dataclass(slots=True)
class HarmonicCandidate:
    timestamp: pd.Timestamp
    direction: str
    confidence: float
    raw_confidence: float
    risk_reward: float
    entry: float
    stop_loss: float
    target_1: float
    target_2: float
    signal_index: int
    metadata: dict[str, float | int | str]


class HarmonicSignalDetector:
    def __init__(
        self,
        config: HarmonicConfig,
        reliability_lookup: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self.config = config
        self.reliability_lookup = reliability_lookup or {}

    def _calibrated_confidence(self, timeframe: str, pattern: str, raw_confidence: float) -> float:
        feedback_key = f"{timeframe}:{pattern}"
        feedback = self.reliability_lookup.get(feedback_key, {})
        win_rate = float(feedback.get("win_rate", 0.5))
        confidence = raw_confidence * (0.6 + 0.8 * win_rate)
        return max(self.config.confidence_floor, min(confidence, 0.99))

    def _compute_atr(self, frame: pd.DataFrame, period: int = 14) -> pd.Series:
        high = frame["high"].astype(float)
        low = frame["low"].astype(float)
        close = frame["close"].astype(float)
        true_range = pd.concat(
            [
                high - low,
                (high - close.shift(1)).abs(),
                (low - close.shift(1)).abs(),
            ],
            axis=1,
        ).max(axis=1)
        return true_range.rolling(period).mean().bfill().ffill()

    def _normalized_swings(self, frame: pd.DataFrame) -> list[tuple[int, float, str]]:
        raw_swings = sorted(
            detect_swings(frame, window=self.config.swing_window),
            key=lambda item: (item[0], 0 if item[2] == "L" else 1),
        )
        swings: list[tuple[int, float, str]] = []

        for index, price, swing_type in raw_swings:
            if swings and index == swings[-1][0]:
                continue

            if swings and swing_type == swings[-1][2]:
                last_index, last_price, last_type = swings[-1]
                if swing_type == "H" and price >= last_price:
                    swings[-1] = (index, price, last_type)
                elif swing_type == "L" and price <= last_price:
                    swings[-1] = (index, price, last_type)
                continue

            swings.append((int(index), float(price), str(swing_type)))

        return swings

    def _sequence_direction(self, swing_types: list[str]) -> str | None:
        if swing_types == ["L", "H", "L", "H", "L"]:
            return "long"
        if swing_types == ["H", "L", "H", "L", "H"]:
            return "short"
        return None

    def _valid_price_structure(self, prices: list[float], direction: str) -> bool:
        x_price, a_price, b_price, c_price, d_price = prices

        if direction == "long":
            return (
                x_price < a_price
                and x_price < b_price < a_price
                and b_price < c_price < a_price
                and d_price < c_price
            )

        return (
            x_price > a_price
            and a_price < b_price < x_price
            and a_price < c_price < b_price
            and d_price > c_price
        )

    def _ratio(self, left: float, middle: float, right: float) -> float:
        return abs(right - middle) / (abs(middle - left) + EPSILON)

    def _in_bounds(self, value: float, bounds: tuple[float, float]) -> bool:
        lower, upper = bounds
        tolerance = self.config.ratio_tolerance
        return (lower - tolerance) <= value <= (upper + tolerance)

    def _ratio_score(self, value: float, bounds: tuple[float, float]) -> float:
        lower, upper = bounds
        midpoint = (lower + upper) / 2.0
        half_width = max((upper - lower) / 2.0, self.config.ratio_tolerance)
        return max(0.0, 1.0 - abs(value - midpoint) / (half_width + self.config.ratio_tolerance))

    def _project_from_xa(self, x_price: float, a_price: float, bounds: tuple[float, float]) -> tuple[float, float]:
        projected = [a_price - ratio * (a_price - x_price) for ratio in bounds]
        return (min(projected), max(projected))

    def _project_from_bc(self, b_price: float, c_price: float, bounds: tuple[float, float]) -> tuple[float, float]:
        projected = [c_price - ratio * (c_price - b_price) for ratio in bounds]
        return (min(projected), max(projected))

    def _prz_bounds(
        self,
        x_price: float,
        a_price: float,
        b_price: float,
        c_price: float,
        pattern_spec: dict[str, tuple[float, float]],
    ) -> tuple[float, float] | None:
        xa_low, xa_high = self._project_from_xa(x_price, a_price, pattern_spec["xd"])
        cd_low, cd_high = self._project_from_bc(b_price, c_price, pattern_spec["cd"])
        prz_low = max(xa_low, cd_low)
        prz_high = min(xa_high, cd_high)
        if prz_low > prz_high:
            return None
        return (prz_low, prz_high)

    def _reversal_score(self, candle: pd.Series, direction: str) -> float:
        open_price = float(candle["open"])
        high_price = float(candle["high"])
        low_price = float(candle["low"])
        close_price = float(candle["close"])
        candle_range = max(high_price - low_price, EPSILON)

        close_position = (close_price - low_price) / candle_range
        upper_wick = high_price - max(open_price, close_price)
        lower_wick = min(open_price, close_price) - low_price
        wick_balance = lower_wick / (lower_wick + upper_wick + EPSILON)

        if direction == "long":
            return max(0.0, min(1.0, 0.65 * close_position + 0.35 * wick_balance))

        return max(0.0, min(1.0, 0.65 * (1.0 - close_position) + 0.35 * (1.0 - wick_balance)))

    def _candidate_from_sequence(
        self,
        timeframe: str,
        pattern: str,
        frame: pd.DataFrame,
        atr_series: pd.Series,
        sequence: list[tuple[int, float, str]],
    ) -> HarmonicCandidate | None:
        pattern_spec = PATTERN_SPECS.get(pattern)
        if pattern_spec is None:
            return None

        indices = [item[0] for item in sequence]
        prices = [item[1] for item in sequence]
        swing_types = [item[2] for item in sequence]
        direction = self._sequence_direction(swing_types)
        if direction is None:
            return None

        if any((right - left) < self.config.min_swing_separation for left, right in zip(indices, indices[1:])):
            return None

        if not self._valid_price_structure(prices, direction):
            return None

        x_price, a_price, b_price, c_price, d_price = prices
        signal_index = indices[-1]
        atr = max(float(atr_series.iloc[signal_index]), EPSILON)

        leg_sizes = [
            abs(a_price - x_price),
            abs(b_price - a_price),
            abs(c_price - b_price),
            abs(d_price - c_price),
        ]
        if min(leg_sizes) / atr < self.config.min_leg_atr_multiple:
            return None

        ratios = {
            "ab": self._ratio(x_price, a_price, b_price),
            "bc": self._ratio(a_price, b_price, c_price),
            "cd": self._ratio(b_price, c_price, d_price),
            "xd": abs(d_price - a_price) / (abs(a_price - x_price) + EPSILON),
        }
        if any(not self._in_bounds(ratios[key], pattern_spec[key]) for key in ["ab", "bc", "cd", "xd"]):
            return None

        prz_bounds = self._prz_bounds(x_price, a_price, b_price, c_price, pattern_spec)
        if prz_bounds is None:
            return None
        prz_low, prz_high = prz_bounds

        if not (prz_low - atr * self.config.entry_prz_tolerance_atr <= d_price <= prz_high + atr * self.config.entry_prz_tolerance_atr):
            return None

        candle = frame.iloc[signal_index]
        entry = float(candle["close"])
        if entry < prz_low:
            distance_to_prz = prz_low - entry
        elif entry > prz_high:
            distance_to_prz = entry - prz_high
        else:
            distance_to_prz = 0.0

        if distance_to_prz > atr * self.config.entry_prz_tolerance_atr:
            return None

        stop_distance = max(
            atr * self.config.stop_buffer_atr,
            atr * self.config.min_stop_atr,
        )
        if direction == "long":
            stop_loss = min(d_price, prz_low) - stop_distance
            target_1 = c_price
            target_2 = a_price
            if not (stop_loss < entry < target_1 < target_2):
                return None
        else:
            stop_loss = max(d_price, prz_high) + stop_distance
            target_1 = c_price
            target_2 = a_price
            if not (target_2 < target_1 < entry < stop_loss):
                return None

        risk_reward = float(compute_risk_reward(entry, stop_loss, target_1))
        if risk_reward < self.config.min_risk_reward:
            return None

        ratio_fit = sum(
            self._ratio_score(ratios[key], pattern_spec[key])
            for key in ["ab", "bc", "cd", "xd"]
        ) / 4.0
        prz_mid = (prz_low + prz_high) / 2.0
        prz_fit = max(
            0.0,
            1.0 - abs(entry - prz_mid) / (atr * self.config.entry_prz_tolerance_atr + EPSILON),
        )
        reversal_fit = self._reversal_score(candle, direction)
        raw_confidence = max(0.0, min(0.99, 0.6 * ratio_fit + 0.25 * prz_fit + 0.15 * reversal_fit))
        confidence = self._calibrated_confidence(
            timeframe=timeframe,
            pattern=pattern,
            raw_confidence=raw_confidence,
        )

        metadata: dict[str, float | int | str] = {
            "pattern": pattern,
            "raw_confidence": float(raw_confidence),
            "d_price": float(d_price),
            "prz_low": float(prz_low),
            "prz_high": float(prz_high),
            "signal_index": int(signal_index),
            "x_index": int(indices[0]),
            "a_index": int(indices[1]),
            "b_index": int(indices[2]),
            "c_index": int(indices[3]),
            "d_index": int(indices[4]),
            "x_price": float(x_price),
            "a_price": float(a_price),
            "b_price": float(b_price),
            "c_price": float(c_price),
            "ratio_ab": float(ratios["ab"]),
            "ratio_bc": float(ratios["bc"]),
            "ratio_cd": float(ratios["cd"]),
            "ratio_xd": float(ratios["xd"]),
        }

        return HarmonicCandidate(
            timestamp=pd.Timestamp(candle["time"]),
            direction=direction,
            confidence=confidence,
            raw_confidence=float(raw_confidence),
            risk_reward=risk_reward,
            entry=float(entry),
            stop_loss=float(stop_loss),
            target_1=float(target_1),
            target_2=float(target_2),
            signal_index=int(signal_index),
            metadata=metadata,
        )

    def detect(self, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
        signals: list[dict[str, object]] = []

        for timeframe, frame in frames.items():
            swings = self._normalized_swings(frame)
            if len(swings) < 5:
                continue

            atr_series = self._compute_atr(frame)
            per_index_best: dict[int, dict[str, object]] = {}

            for start in range(len(swings) - 4):
                sequence = swings[start : start + 5]
                for pattern in self.config.patterns:
                    candidate = self._candidate_from_sequence(
                        timeframe=timeframe,
                        pattern=pattern,
                        frame=frame,
                        atr_series=atr_series,
                        sequence=sequence,
                    )
                    if candidate is None:
                        continue

                    signal = TradingSignal(
                        timestamp=candidate.timestamp,
                        source="harmonic_rule_engine",
                        timeframe=timeframe,
                        direction=candidate.direction,
                        confidence=candidate.confidence,
                        risk_reward=candidate.risk_reward,
                        entry=candidate.entry,
                        stop_loss=candidate.stop_loss,
                        target_1=candidate.target_1,
                        target_2=candidate.target_2,
                        metadata=candidate.metadata,
                    ).to_dict()

                    previous = per_index_best.get(candidate.signal_index)
                    if previous is None or (
                        float(signal["confidence"]),
                        float(signal["risk_reward"]),
                    ) > (
                        float(previous["confidence"]),
                        float(previous["risk_reward"]),
                    ):
                        per_index_best[candidate.signal_index] = signal

            signals.extend(per_index_best.values())

        if not signals:
            return pd.DataFrame(
                columns=[
                    "timestamp",
                    "source",
                    "timeframe",
                    "direction",
                    "confidence",
                    "risk_reward",
                    "entry",
                    "stop_loss",
                    "target_1",
                    "target_2",
                    "pattern",
                    "raw_confidence",
                    "d_price",
                    "prz_low",
                    "prz_high",
                ]
            )

        signal_frame = pd.DataFrame(signals)
        return signal_frame.sort_values("timestamp").reset_index(drop=True)
