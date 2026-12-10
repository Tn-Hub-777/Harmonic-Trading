"""ml4t lookahead-bias check: results for past bars must not change when more data is appended."""
import numpy as np
import pandas as pd

from adaptive_trading.config import FeatureConfig
from adaptive_trading.features import build_feature_frame
from harmonic.swing_detector import detect_swings
from trading.strategy import HarmonicStrategy, StrategyConfig
from trading.marketdata import prepare_bars

from .conftest import path_to_bars


def _random_walk(n=3000, seed=1, freq="15min", tf="15m"):
    rng = np.random.default_rng(seed)
    close = 1800 + np.cumsum(rng.normal(0, 1.5, n))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + rng.uniform(0, 1, n)
    low = np.minimum(open_, close) - rng.uniform(0, 1, n)
    df = pd.DataFrame({"time": pd.date_range("2024-01-01", periods=n, freq=freq), "open": open_, "high": high,
                       "low": low, "close": close, "spread": 20.0})
    return prepare_bars(df, tf, tz_mode="0")


def test_swings_known_only_after_confirmation():
    bars = _random_walk()
    full = detect_swings(bars, 3)
    for cut in (500, 1234, 2500):
        part = detect_swings(bars.iloc[:cut], 3)
        expected = [s for s in full if s.confirmed_index < cut]
        assert part == expected


def test_signals_stable_when_data_appended():
    bars = _random_walk(n=6000, seed=7)
    strat = HarmonicStrategy(StrategyConfig(ratio_tolerance=0.1), "15m")
    full = strat.generate_signals(bars)
    assert full, "random walk should produce some loose-tolerance patterns"
    for cut in (2000, 4000):
        part = strat.generate_signals(bars.iloc[:cut])
        expect = [(s.bar_index, s.pattern, s.direction, round(s.stop_loss, 6)) for s in full if s.bar_index < cut]
        got = [(s.bar_index, s.pattern, s.direction, round(s.stop_loss, 6)) for s in part]
        assert got == expect


def test_signal_time_is_close_of_confirmation_bar():
    bars = path_to_bars([150, 100, 200, 138.2, 176.4, 121.4, 200], bars_per_leg=12)
    for s in HarmonicStrategy(StrategyConfig(), "15m").generate_signals(bars):
        assert s.signal_time == bars["close_time"].iloc[s.bar_index]
        assert s.bar_index > s.pivot_indices[-1]


def test_higher_timeframe_features_use_closed_bars_only():
    from adaptive_trading.features import compute_market_features
    m5 = _random_walk(n=2000, freq="5min", tf="5m")
    h1_raw = m5.set_index("time")[["open", "high", "low", "close"]].resample("1h").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    h1 = prepare_bars(h1_raw, "1h", tz_mode="0")
    merged, _ = build_feature_frame({"5m": m5, "1h": h1}, FeatureConfig(), "5m")
    h1_feat = compute_market_features(h1, FeatureConfig(), "1h_").set_index("close_time")["1h_atr"]
    assert len(merged) > 100
    for _, row in merged.iterrows():
        known = h1_feat[h1_feat.index <= row["close_time"]]
        assert row["1h_atr"] == known.iloc[-1]
