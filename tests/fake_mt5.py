"""In-memory stand-in for the MetaTrader5 module so live code is testable without a terminal."""
from types import SimpleNamespace

import numpy as np
import pandas as pd


class FakeMT5:
    TIMEFRAME_M1, TIMEFRAME_M5, TIMEFRAME_M15, TIMEFRAME_M30, TIMEFRAME_H1, TIMEFRAME_H4 = 1, 5, 15, 30, 16385, 16388
    ACCOUNT_TRADE_MODE_DEMO, ACCOUNT_TRADE_MODE_REAL = 0, 2
    TRADE_ACTION_DEAL = 1
    ORDER_TYPE_BUY, ORDER_TYPE_SELL = 0, 1
    POSITION_TYPE_BUY, POSITION_TYPE_SELL = 0, 1
    ORDER_FILLING_FOK, ORDER_FILLING_IOC, ORDER_FILLING_RETURN = 0, 1, 2
    ORDER_TIME_GTC = 0
    TRADE_RETCODE_DONE, TRADE_RETCODE_PLACED = 10009, 10008

    def __init__(self, bars=None, trade_mode=0, equity=10000.0, symbols=("XAUUSD.m",)):
        self.bars = bars  # DataFrame of closed bars (the fake appends a forming bar)
        self.trade_mode = trade_mode
        self.equity = equity
        self.symbols = set(symbols)
        self.selected = set()
        self.orders = []
        self.open_positions = []
        self.initialized = False
        self.fail_init = 0
        self.tick_time = 1_700_000_000
        self.bid, self.ask = 2000.0, 2000.25

    # connection
    def initialize(self, **kwargs):
        if self.fail_init > 0:
            self.fail_init -= 1
            return False
        self.initialized = True
        return True

    def shutdown(self):
        self.initialized = False

    def last_error(self):
        return (1, "fake")

    def terminal_info(self):
        return SimpleNamespace() if self.initialized else None

    def account_info(self):
        if not self.initialized:
            return None
        return SimpleNamespace(login=1, server="Fake-Demo", equity=self.equity, balance=self.equity,
                               trade_mode=self.trade_mode, leverage=100)

    # symbols
    def symbols_get(self, pattern):
        return [SimpleNamespace(name=n) for n in self.symbols]

    def symbol_info(self, name):
        if name not in self.symbols:
            return None
        return SimpleNamespace(name=name, trade_contract_size=100.0, point=0.01, digits=2, volume_min=0.01,
                               volume_step=0.01, volume_max=100.0, trade_tick_value=1.0, trade_tick_size=0.01,
                               filling_mode=2)

    def symbol_select(self, name, enable):
        self.selected.add(name)
        return name in self.symbols

    def symbol_info_tick(self, name):
        return SimpleNamespace(time=self.tick_time, bid=self.bid, ask=self.ask)

    # data
    def copy_rates_from_pos(self, symbol, tf, start, count):
        df = self.bars.tail(count)
        out = np.zeros(len(df), dtype=[("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"),
                                        ("close", "f8"), ("tick_volume", "i8"), ("spread", "i4"),
                                        ("real_volume", "i8")])
        out["time"] = ((df["time"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).to_numpy()
        for c in ("open", "high", "low", "close"):
            out[c] = df[c].to_numpy()
        out["spread"] = 20
        return out

    # trading
    def positions_get(self, symbol=None):
        return tuple(self.open_positions)

    def order_send(self, request):
        self.orders.append(request)
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, comment="done", order=len(self.orders),
                               price=request["price"], volume=request["volume"])
