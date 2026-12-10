"""Loading and validating MT5 bar data.

Conventions (see ml4t validate-data / calendar-ops):
* ``time`` is the bar OPEN time in broker *server* time (naive), exactly as MT5
  exports it. Rollover/swap and daily boundaries are server-time based.
* ``close_time`` = open + timeframe. A bar's values are only usable at/after it.
* ``time_utc`` converts server time with a configurable rule. Most MT5 brokers
  (incl. MetaQuotes-Demo) run "New York close" time: UTC+2 in winter, UTC+3 when
  US DST is active, i.e. server = America/New_York + 7h.
* MT5 OHLC are BID prices; ``spread`` is in points (ask = bid + spread * point).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TIMEFRAME_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240}
DEFAULT_FILES = {"5m": "xauusd_m5.csv", "15m": "xauusd_m15.csv", "1h": "xauusd_h1.csv"}


def server_to_utc(times: pd.Series, mode: str = "ny+7") -> pd.Series:
    """Convert naive server timestamps to tz-aware UTC.

    mode: "ny+7" (default, DST-aware) or a fixed offset like "+2" / "-5" / "0".
    """
    times = pd.to_datetime(times)
    if mode == "ny+7":
        shifted = (times - pd.Timedelta(hours=7)).dt.tz_localize(
            "America/New_York", ambiguous="NaT", nonexistent="shift_forward"
        )
        utc = shifted.dt.tz_convert("UTC")
        # Ambiguous fall-back hour: fill by assuming standard time (+2).
        fallback = (times - pd.Timedelta(hours=2)).dt.tz_localize("UTC")
        return utc.fillna(fallback)
    offset = float(mode)
    return (times - pd.Timedelta(hours=offset)).dt.tz_localize("UTC")


def _normalize_columns(columns) -> list[str]:
    return [str(c).strip().lower().replace("<", "").replace(">", "") for c in columns]


def validate_bars(df: pd.DataFrame, timeframe: str, name: str = "") -> pd.DataFrame:
    """OHLC sanity, duplicates and gap report. Logs problems instead of hiding them."""
    label = name or timeframe
    bad_ohlc = (
        (df["high"] < df["low"])
        | (df["high"] < df[["open", "close"]].max(axis=1))
        | (df["low"] > df[["open", "close"]].min(axis=1))
    )
    if bad_ohlc.any():
        log.warning("%s: dropping %d bars with inconsistent OHLC", label, int(bad_ohlc.sum()))
        df = df.loc[~bad_ohlc]

    dupes = df["time"].duplicated(keep="last")
    if dupes.any():
        log.warning("%s: dropping %d duplicate timestamps (kept last)", label, int(dupes.sum()))
        df = df.loc[~dupes]

    step = pd.Timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
    gaps = df["time"].diff()
    # Weekend/holiday closures are expected; flag intra-week gaps > 1 day.
    weekday_gap = (gaps > pd.Timedelta(days=1)) & (gaps < pd.Timedelta(days=2)) & (
        df["time"].dt.day_of_week.between(1, 4)
    )
    if weekday_gap.any():
        log.info("%s: %d intra-week gaps > 1 day (holidays / missing data)", label, int(weekday_gap.sum()))
    if len(df) and (gaps.dropna() < step).any():
        log.warning("%s: bars closer than one %s step found", label, timeframe)
    return df.reset_index(drop=True)


def prepare_bars(df: pd.DataFrame, timeframe: str, tz_mode: str = "ny+7") -> pd.DataFrame:
    """Add close_time / time_utc / spread columns to a frame with time+OHLC."""
    df = df.sort_values("time").reset_index(drop=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df = df.dropna(subset=["time", "open", "high", "low", "close"])
    df = validate_bars(df, timeframe)
    if "spread" not in df.columns:
        df["spread"] = np.nan
    df["spread"] = pd.to_numeric(df["spread"], errors="coerce").astype(float)
    df["close_time"] = df["time"] + pd.Timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
    df["time_utc"] = server_to_utc(df["time"], tz_mode)
    df["timeframe"] = timeframe
    return df


def load_mt5_csv(path: Path, timeframe: str, tz_mode: str = "ny+7") -> pd.DataFrame:
    """Load an MT5 'Export Bars' tab-separated file."""
    df = pd.read_csv(path, sep="\t")
    df.columns = _normalize_columns(df.columns)
    if "date" in df.columns and "time" in df.columns:
        df["time"] = pd.to_datetime(
            df["date"].astype(str) + " " + df["time"].astype(str), format="%Y.%m.%d %H:%M:%S", errors="coerce"
        )
        df = df.drop(columns=["date"])
    missing = [c for c in ["time", "open", "high", "low", "close"] if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return prepare_bars(df, timeframe, tz_mode)


def load_timeframe(data_dir: Path, timeframe: str, tz_mode: str = "ny+7", max_rows: int | None = None) -> pd.DataFrame:
    path = Path(data_dir) / DEFAULT_FILES[timeframe]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Export {timeframe} XAUUSD bars from MT5 (History Center / Export Bars) "
            f"into the data/ folder - see README."
        )
    df = load_mt5_csv(path, timeframe, tz_mode)
    if max_rows:
        df = df.tail(max_rows).reset_index(drop=True)
    return df
