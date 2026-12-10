"""Potential Reversal Zone: the band formed by the XA retracement target and the
BC projection of each pattern. Used for reporting and to require that D actually
completed inside the zone."""
from __future__ import annotations

from .config import PATTERN_RULES


def calculate_prz(pattern_name: str, prices: tuple[float, float, float, float, float]) -> dict[str, float]:
    X, A, B, C, _ = prices
    rules = PATTERN_RULES[pattern_name]
    xa = A - X
    bc = C - B
    levels = []
    for ratio in rules["XD"]:
        levels.append(A - ratio * xa)
    for ratio in rules["CD"]:
        levels.append(C - ratio * bc)
    low, high = min(levels), max(levels)
    return {"prz_low": float(low), "prz_high": float(high), "mid": float((low + high) / 2.0)}
