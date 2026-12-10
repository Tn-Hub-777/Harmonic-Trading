"""Fibonacci ratio rules for the XABCD harmonic patterns (Carney definitions).

Ratios:
    AB = |B - A| / |A - X|   (retracement of XA)
    BC = |C - B| / |B - A|   (retracement of AB)
    CD = |D - C| / |C - B|   (extension of BC)
    XD = |D - A| / |A - X|   (retracement / extension of XA measured from A)

The 5-point "shark" (0XABC) does not fit this template and was removed.
"""

PATTERN_RULES: dict[str, dict[str, tuple[float, float]]] = {
    "gartley": {
        "AB": (0.618, 0.618),
        "BC": (0.382, 0.886),
        "CD": (1.272, 1.618),
        "XD": (0.786, 0.786),
    },
    "bat": {
        "AB": (0.382, 0.50),
        "BC": (0.382, 0.886),
        "CD": (1.618, 2.618),
        "XD": (0.886, 0.886),
    },
    "butterfly": {
        "AB": (0.786, 0.786),
        "BC": (0.382, 0.886),
        "CD": (1.618, 2.618),
        "XD": (1.272, 1.618),
    },
    "crab": {
        "AB": (0.382, 0.618),
        "BC": (0.382, 0.886),
        "CD": (2.24, 3.618),
        "XD": (1.618, 1.618),
    },
}

DEFAULT_PATTERNS: tuple[str, ...] = tuple(PATTERN_RULES)
