from __future__ import annotations

from .config import PATTERN_RULES
from .fib_utils import in_range, leg_ratio, normalized_error


def compute_ratios(prices: tuple[float, float, float, float, float]) -> dict[str, float]:
    X, A, B, C, D = prices
    return {
        "AB": leg_ratio(X, A, B),
        "BC": leg_ratio(A, B, C),
        "CD": leg_ratio(B, C, D),
        "XD": abs(D - A) / (abs(A - X) + 1e-12),
    }


def validate_pattern(name: str, prices: tuple[float, float, float, float, float], tol: float = 0.05) -> dict | None:
    """Return {"confidence", "ratios"} if every ratio is inside its band, else None.

    Confidence is in [0, 1]: 1 - mean normalized distance from each band's centre.
    """
    rules = PATTERN_RULES[name]
    ratios = compute_ratios(prices)
    errors = []
    for key, (low, high) in rules.items():
        value = ratios[key]
        if not in_range(value, low, high, tol):
            return None
        errors.append(normalized_error(value, low, high, tol))
    confidence = max(0.0, min(1.0, 1.0 - sum(errors) / len(errors)))
    return {"confidence": round(confidence, 4), "ratios": ratios}
