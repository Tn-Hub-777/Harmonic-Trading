from __future__ import annotations

import pandas as pd


def wilder_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Trailing Wilder ATR. Value at bar i only uses bars <= i."""
    high, low, close = df["high"].astype(float), df["low"].astype(float), df["close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
