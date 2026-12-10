import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trading.marketdata import prepare_bars  # noqa: E402


def path_to_bars(points, bars_per_leg=10, start="2024-01-02 00:00", freq_min=15, spread=20.0, noise=0.0, seed=0):
    """Piecewise-linear close path through ``points`` -> OHLC bars (bid) with a spread column."""
    rng = np.random.default_rng(seed)
    closes = [points[0]]
    for a, b in zip(points[:-1], points[1:]):
        closes.extend(np.linspace(a, b, bars_per_leg + 1)[1:])
    closes = np.array(closes, dtype=float)
    if noise:
        closes = closes + rng.normal(0, noise, len(closes))
    opens = np.r_[closes[0], closes[:-1]]
    highs = np.maximum(opens, closes) + 0.05
    lows = np.minimum(opens, closes) - 0.05
    times = pd.date_range(start, periods=len(closes), freq=f"{freq_min}min")
    df = pd.DataFrame({"time": times, "open": opens, "high": highs, "low": lows, "close": closes,
                       "spread": spread})
    return prepare_bars(df, f"{freq_min}m" if freq_min != 60 else "1h", tz_mode="0")


# Bullish Gartley: XA=100, AB=0.618, BC=0.618, XD=0.786 (CD ~1.44)
GARTLEY_BULL = [150.0, 100.0, 200.0, 138.2, 176.4, 121.4, 200.0]


@pytest.fixture
def gartley_bars():
    return path_to_bars(GARTLEY_BULL, bars_per_leg=12)


@pytest.fixture
def gartley_bear_bars():
    mirrored = [400.0 - p for p in GARTLEY_BULL]
    return path_to_bars(mirrored, bars_per_leg=12)
