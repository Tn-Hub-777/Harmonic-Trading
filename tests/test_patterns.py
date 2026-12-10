from harmonic.pattern_engine import HarmonicEngine
from harmonic.pattern_rules import validate_pattern
from harmonic.swing_detector import detect_swings, iter_zigzag
from trading.strategy import HarmonicStrategy, StrategyConfig


def test_gartley_ratios_validate():
    assert validate_pattern("gartley", (100.0, 200.0, 138.2, 176.4, 121.4)) is not None
    # AB far from 0.618 must fail (old absolute tolerance made Gartley unreachable / too loose)
    assert validate_pattern("gartley", (100.0, 200.0, 160.0, 176.4, 121.4)) is None


def test_confidence_bounded():
    res = validate_pattern("gartley", (100.0, 200.0, 138.2, 176.4, 121.4))
    assert 0.0 <= res["confidence"] <= 1.0


def test_swings_alternate_and_are_confirmed_later(gartley_bars):
    swings = detect_swings(gartley_bars, window=3)
    assert all(s.confirmed_index == s.index + 3 for s in swings)
    snapshot = None
    for _, snap in iter_zigzag(swings):
        snapshot = snap
    kinds = [s.kind for s in snapshot]
    assert all(a != b for a, b in zip(kinds, kinds[1:]))


def test_detects_bullish_gartley_with_correct_geometry(gartley_bars):
    found = HarmonicEngine(swing_window=3).detect(gartley_bars)
    gartleys = [p for p in found if p["pattern"] == "gartley"]
    assert gartleys, found
    p = gartleys[0]
    assert p["direction"] == "long"
    assert p["confirmed_index"] == p["D_index"] + 3


def test_bearish_mirror(gartley_bear_bars):
    found = HarmonicEngine(swing_window=3).detect(gartley_bear_bars)
    assert any(p["pattern"] == "gartley" and p["direction"] == "short" for p in found)


def test_signal_levels_on_correct_side(gartley_bars, gartley_bear_bars):
    for bars in (gartley_bars, gartley_bear_bars):
        for s in HarmonicStrategy(StrategyConfig(swing_window=3), "15m").generate_signals(bars):
            if s.direction == "long":
                assert s.stop_loss < s.d_price < s.target
                assert s.stop_loss < s.reference_price < s.target
            else:
                assert s.stop_loss > s.d_price > s.target
                assert s.stop_loss > s.reference_price > s.target


def test_unknown_pattern_rejected():
    import pytest
    with pytest.raises(ValueError):
        HarmonicEngine(patterns=("shark",))
