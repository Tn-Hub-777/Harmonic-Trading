"""Ratio helpers. Tolerance is *relative* to the rule bounds, so wide and narrow
rules are treated consistently (the old absolute +-0.03 made Gartley unreachable)."""

EPSILON = 1e-12


def leg_ratio(p1: float, p2: float, p3: float) -> float:
    """|p3 - p2| / |p2 - p1|."""
    return abs(p3 - p2) / (abs(p2 - p1) + EPSILON)


def in_range(value: float, low: float, high: float, tol: float) -> bool:
    return low * (1.0 - tol) <= value <= high * (1.0 + tol)


def normalized_error(value: float, low: float, high: float, tol: float) -> float:
    """0 at the centre of the band, 1 at the tolerance edge."""
    mid = (low + high) / 2.0
    half_width = (high - low) / 2.0 + tol * mid
    return min(abs(value - mid) / (half_width + EPSILON), 1.0)
