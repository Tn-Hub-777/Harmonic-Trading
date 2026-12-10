"""Stop and target placement for a completed XABCD pattern.

Stop: beyond D (the pattern's invalidation point) by ``stop_atr_mult`` x ATR.
Targets: Fibonacci retracements of the AD leg measured from D.
"""
from __future__ import annotations


def compute_levels(
    prices: tuple[float, float, float, float, float],
    direction: str,
    atr: float,
    stop_atr_mult: float = 1.0,
    tp1_ratio: float = 0.382,
    tp2_ratio: float = 0.618,
) -> dict[str, float]:
    _, A, _, _, D = prices
    ad = A - D  # positive for bullish (D low, A high), negative for bearish
    buffer = stop_atr_mult * atr
    stop_loss = D - buffer if direction == "long" else D + buffer
    return {
        "stop_loss": float(stop_loss),
        "tp1": float(D + tp1_ratio * ad),
        "tp2": float(D + tp2_ratio * ad),
    }
