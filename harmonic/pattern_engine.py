"""Causal XABCD harmonic pattern engine.

Patterns are evaluated every time the alternating swing sequence changes, using
only swings confirmed so far. A detection is stamped at ``confirmed_index`` - the
bar at whose close the D pivot became known - never at the D bar itself.
"""
from __future__ import annotations

from .config import DEFAULT_PATTERNS, PATTERN_RULES
from .deduplicator import remove_duplicates
from .pattern_rules import validate_pattern
from .prz import calculate_prz
from .swing_detector import Swing, detect_swings, iter_zigzag


def _alternates(points: tuple[Swing, ...]) -> bool:
    return all(points[k].kind != points[k + 1].kind for k in range(len(points) - 1))


class HarmonicEngine:
    def __init__(self, patterns=DEFAULT_PATTERNS, swing_window: int = 3, ratio_tolerance: float = 0.05) -> None:
        unknown = set(patterns) - set(PATTERN_RULES)
        if unknown:
            raise ValueError(f"Unknown harmonic patterns: {sorted(unknown)}")
        self.patterns = tuple(patterns)
        self.swing_window = swing_window
        self.ratio_tolerance = ratio_tolerance

    def detect(self, df) -> list[dict]:
        swings = detect_swings(df, window=self.swing_window)
        found: list[dict] = []
        last_snapshot = None

        for confirmed_index, snapshot in iter_zigzag(swings):
            if len(snapshot) < 5 or snapshot == last_snapshot:
                continue
            last_snapshot = snapshot
            if not _alternates(snapshot):
                continue
            X, A, B, C, D = snapshot
            direction = "long" if D.kind == "L" else "short"
            prices = (X.price, A.price, B.price, C.price, D.price)

            for name in self.patterns:
                result = validate_pattern(name, prices, tol=self.ratio_tolerance)
                if result is None:
                    continue
                found.append(
                    {
                        "pattern": name,
                        "direction": direction,
                        "confidence": result["confidence"],
                        "ratios": result["ratios"],
                        "prices": prices,
                        "pivot_indices": (X.index, A.index, B.index, C.index, D.index),
                        "D_price": D.price,
                        "D_index": D.index,
                        "confirmed_index": confirmed_index,
                        "PRZ": calculate_prz(name, prices),
                    }
                )
        return remove_duplicates(found)
