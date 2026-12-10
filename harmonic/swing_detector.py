"""Causal fractal swing detection.

A swing high at bar ``i`` needs ``window`` bars on each side, so it is only
*known* at the close of bar ``i + window`` (``confirmed_index``). Everything
downstream must use ``confirmed_index`` as the earliest time the swing can be
acted on - using ``index`` would be look-ahead.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class Swing:
    index: int            # bar where the extreme occurred
    price: float
    kind: str             # "H" or "L"
    confirmed_index: int  # first bar at whose close the swing is known


def _centered_extreme(values: np.ndarray, window: int, func) -> np.ndarray:
    series = pd.Series(values)
    return func(series.rolling(2 * window + 1, center=True)).to_numpy()


def detect_swings(df: pd.DataFrame, window: int = 3) -> list[Swing]:
    """Raw fractal pivots (may contain consecutive same-kind pivots)."""
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    n = len(highs)
    if n < 2 * window + 1:
        return []

    max_c = _centered_extreme(highs, window, lambda r: r.max())
    min_c = _centered_extreme(lows, window, lambda r: r.min())
    # Strictly greater than the left window so flat tops produce a single pivot.
    left_max = pd.Series(highs).shift(1).rolling(window).max().to_numpy()
    left_min = pd.Series(lows).shift(1).rolling(window).min().to_numpy()

    is_high = (highs == max_c) & (highs > left_max)
    is_low = (lows == min_c) & (lows < left_min)

    swings: list[Swing] = []
    for i in np.flatnonzero(is_high | is_low):
        h, l = bool(is_high[i]), bool(is_low[i])
        if h and l:
            continue  # outside bar that is both - ambiguous ordering, skip
        swings.append(
            Swing(
                index=int(i),
                price=float(highs[i] if h else lows[i]),
                kind="H" if h else "L",
                confirmed_index=int(i + window),
            )
        )
    return swings


def iter_zigzag(swings: list[Swing]):
    """Yield (confirmed_index, zigzag_snapshot) each time the alternating swing
    sequence changes. Consecutive same-kind pivots keep the more extreme one.

    Each snapshot only contains swings confirmed at or before ``confirmed_index``.
    """
    zigzag: list[Swing] = []
    for swing in sorted(swings, key=lambda s: (s.confirmed_index, s.index)):
        if zigzag and zigzag[-1].kind == swing.kind:
            last = zigzag[-1]
            more_extreme = swing.price > last.price if swing.kind == "H" else swing.price < last.price
            if not more_extreme:
                continue
            zigzag[-1] = swing
        else:
            zigzag.append(swing)
        yield swing.confirmed_index, tuple(zigzag[-5:])
