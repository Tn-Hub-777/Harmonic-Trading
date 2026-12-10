import pandas as pd
import pytest

from trading.backtest import Backtester, BacktestConfig, CostModel, _rollovers
from trading.instrument import XAUUSD
from trading.sizing import floor_to_step, lots_for_risk
from trading.strategy import HarmonicStrategy, Signal, StrategyConfig

from .conftest import path_to_bars


def _bars(rows, start="2024-01-02 00:00"):
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["time"] = pd.date_range(start, periods=len(df), freq="15min")
    df["spread"] = 20.0
    from trading.marketdata import prepare_bars
    return prepare_bars(df, "15m", tz_mode="0")


def _signal(direction="long", stop=1990.0, target=2030.0, bar_index=0):
    return Signal(timeframe="15m", pattern="gartley", direction=direction, confidence=0.9, bar_index=bar_index,
                  signal_time=pd.Timestamp("2024-01-02 00:15"), reference_price=2000.0, d_price=1995.0,
                  stop_loss=stop, tp1=2015.0, tp2=target, target=target, atr=5.0)


NO_COST = CostModel(default_spread_points=0, min_spread_points=0, slippage_points=0, swap_long_per_lot=0,
                    swap_short_per_lot=0)


def _bt(costs=NO_COST, equity=10000.0, risk=0.01):
    return Backtester(HarmonicStrategy(StrategyConfig(min_rr=0.1), "15m"), costs,
                      BacktestConfig(starting_equity=equity, risk_per_trade=risk))


def test_fill_is_next_bar_open_not_signal_price():
    bars = _bars([(2000, 2001, 1999, 2000), (2002, 2003, 2001, 2002), (2002, 2040, 2001, 2035)])
    bars["spread"] = 0.0
    trades, _ = _bt().run(bars, [_signal()])
    assert trades.iloc[0]["entry"] == pytest.approx(2002.0)
    assert trades.iloc[0]["status"] == "tp"


def test_same_bar_stop_and_target_counts_as_stop():
    bars = _bars([(2000, 2001, 1999, 2000), (2000, 2040, 1980, 2000)])
    bars["spread"] = 0.0
    trades, _ = _bt().run(bars, [_signal()])
    assert trades.iloc[0]["status"] == "sl"
    assert trades.iloc[0]["net_pnl"] < 0


def test_gap_through_stop_fills_at_open():
    bars = _bars([(2000, 2001, 1999, 2000), (2001, 2002, 2000, 2001), (1980, 1981, 1975, 1978)])
    bars["spread"] = 0.0
    trades, _ = _bt().run(bars, [_signal()])
    assert trades.iloc[0]["status"] == "sl_gap"
    assert trades.iloc[0]["exit"] == pytest.approx(1980.0)


def test_spread_and_slippage_reduce_pnl():
    bars = _bars([(2000, 2001, 1999, 2000), (2002, 2003, 2001, 2002), (2002, 2040, 2001, 2035)])
    gross, _ = _bt().run(bars, [_signal()])
    costly, _ = _bt(CostModel(default_spread_points=50, min_spread_points=50, slippage_points=10,
                              swap_long_per_lot=0)).run(bars, [_signal()])
    assert costly.iloc[0]["entry"] == pytest.approx(2002.0 + 0.50 + 0.10)
    assert costly.iloc[0]["net_pnl"] < gross.iloc[0]["net_pnl"]
    assert costly.iloc[0]["spread_cost"] > 0


def test_below_min_lot_is_skipped_not_rounded_up():
    bars = _bars([(2000, 2001, 1999, 2000), (2002, 2003, 2001, 2002), (2002, 2040, 2001, 2035)])
    trades, info = _bt(equity=100.0, risk=0.005).run(bars, [_signal()])  # $0.50 risk / $12 stop -> 0.0004 lots
    assert trades.empty
    assert info["skipped"]["below_min_lot"] == 1


def test_timeout_and_short_side():
    rows = [(2000, 2001, 1999, 2000)] + [(2000, 2001, 1999, 2000)] * 5
    bars = _bars(rows)
    bt = Backtester(HarmonicStrategy(StrategyConfig(min_rr=0.1, max_hold_bars=3), "15m"), NO_COST,
                    BacktestConfig(starting_equity=10000, risk_per_trade=0.01))
    trades, _ = bt.run(bars, [_signal("short", stop=2010.0, target=1970.0)])
    assert trades.iloc[0]["status"] == "timeout"
    assert trades.iloc[0]["bars_held"] == 3


def test_rollover_counts_triple_wednesday():
    assert _rollovers(pd.Timestamp("2024-01-02 20:00"), pd.Timestamp("2024-01-02 23:00")) == 0  # same day
    assert _rollovers(pd.Timestamp("2024-01-02 20:00"), pd.Timestamp("2024-01-03 01:00")) == 1  # Tue->Wed
    assert _rollovers(pd.Timestamp("2024-01-03 20:00"), pd.Timestamp("2024-01-04 01:00")) == 3  # Wed->Thu


def test_lot_sizing():
    assert floor_to_step(0.0299999, 0.01) == 0.02
    # $100 risk, $10 stop, 100 oz/lot -> 0.10 lots
    assert lots_for_risk(10000, 0.01, 10.0, XAUUSD) == pytest.approx(0.10)
    assert lots_for_risk(100, 0.01, 10.0, XAUUSD) == 0.0
    # margin cap: 1:100 leverage, 50% margin use, price 2000 -> 1000*0.5*100/(2000*100) = 0.25 lots max
    assert lots_for_risk(1000, 0.5, 1.0, XAUUSD, price=2000.0) == pytest.approx(0.25)


def test_end_to_end_on_synthetic_pattern():
    bars = path_to_bars([150, 100, 200, 138.2, 176.4, 121.4, 200], bars_per_leg=12)
    strat = HarmonicStrategy(StrategyConfig(), "15m")
    trades, info = Backtester(strat, CostModel(), BacktestConfig(starting_equity=100000)).run(bars)
    assert info["signals"] >= 1
    assert (trades["status"] == "tp").any()
