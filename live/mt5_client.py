"""Thin, testable wrapper around the MetaTrader5 package.

Fixes vs the old mt5_connector.py: credentials from .env, retry/backoff,
shutdown on failed login, symbol auto-detection + symbol_select, closed-bar-only
data (start_pos=1), correct history API (copy_rates_range), order filling-mode
detection, and broker contract specs for sizing.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import pandas as pd

from trading.instrument import InstrumentSpec
from trading.marketdata import prepare_bars

log = logging.getLogger(__name__)

SYMBOL_CANDIDATES = ("XAUUSD", "XAUUSD.m", "XAUUSDm", "XAUUSD.a", "XAUUSD.pro", "XAUUSD+", "GOLD", "XAUUSD.r")
TF_ATTR = {"1m": "TIMEFRAME_M1", "5m": "TIMEFRAME_M5", "15m": "TIMEFRAME_M15", "30m": "TIMEFRAME_M30",
           "1h": "TIMEFRAME_H1", "4h": "TIMEFRAME_H4"}


class MT5Error(RuntimeError):
    pass


@dataclass(slots=True)
class OrderResult:
    ok: bool
    retcode: int
    comment: str
    ticket: int = 0
    price: float = 0.0
    volume: float = 0.0


def _import_mt5():
    try:
        import MetaTrader5 as mt5  # Windows only
    except ImportError as exc:  # pragma: no cover
        raise MT5Error("The MetaTrader5 package is not installed (Windows only): pip install MetaTrader5") from exc
    return mt5


class MT5Client:
    def __init__(self, login: int | None, password: str, server: str, terminal_path: str = "",
                 magic: int = 770021, deviation_points: int = 30, mt5_module=None) -> None:
        self.mt5 = mt5_module or _import_mt5()
        self.login, self.password, self.server = login, password, server
        self.terminal_path = terminal_path
        self.magic = magic
        self.deviation = deviation_points
        self.symbol: str | None = None

    # ------------------------------------------------------------ connection
    def connect(self, retries: int = 5, backoff: float = 5.0) -> None:
        kwargs = {}
        if self.terminal_path:
            kwargs["path"] = self.terminal_path
        if self.login:
            kwargs.update(login=int(self.login), password=self.password, server=self.server)
        for attempt in range(1, retries + 1):
            if self.mt5.initialize(**kwargs):
                info = self.mt5.account_info()
                if info is not None:
                    log.info("Connected to MT5 account %s on %s", info.login, info.server)
                    return
            err = self.mt5.last_error()
            self.mt5.shutdown()
            log.warning("MT5 connect attempt %d/%d failed: %s", attempt, retries, err)
            if attempt < retries:
                time.sleep(backoff * attempt)
        raise MT5Error(f"Could not connect to MT5 after {retries} attempts: {self.mt5.last_error()}")

    def ensure_connected(self) -> None:
        if self.mt5.terminal_info() is None or self.mt5.account_info() is None:
            log.warning("MT5 connection lost - reconnecting")
            self.mt5.shutdown()
            self.connect()
            if self.symbol:
                self.mt5.symbol_select(self.symbol, True)

    def shutdown(self) -> None:
        self.mt5.shutdown()

    # ---------------------------------------------------------------- symbol
    def resolve_symbol(self, preferred: str = "") -> str:
        candidates = [preferred] if preferred else []
        candidates += [c for c in SYMBOL_CANDIDATES if c != preferred]
        found = self.mt5.symbols_get("*XAU*") or ()
        candidates += [s.name for s in found if s.name.upper().startswith("XAUUSD")]
        for name in candidates:
            if name and self.mt5.symbol_info(name) is not None and self.mt5.symbol_select(name, True):
                self.symbol = name
                log.info("Trading symbol: %s", name)
                return name
        raise MT5Error(f"No gold symbol found at this broker (tried {candidates}). Set MT5_SYMBOL in .env.")

    def spec(self) -> tuple[InstrumentSpec, float]:
        """Contract spec + USD value of a 1.0 price move for 1.0 lot."""
        info = self.mt5.symbol_info(self.symbol)
        acct = self.mt5.account_info()
        spec = InstrumentSpec(
            symbol=self.symbol, contract_size=float(info.trade_contract_size), point=float(info.point),
            digits=int(info.digits), volume_min=float(info.volume_min), volume_step=float(info.volume_step),
            volume_max=float(info.volume_max), leverage=float(getattr(acct, "leverage", 100) or 100),
        )
        tick_size = float(info.trade_tick_size or info.point)
        value_per_unit = float(info.trade_tick_value) / tick_size if info.trade_tick_value else spec.contract_size
        return spec, value_per_unit

    # ------------------------------------------------------------------ data
    def closed_bars(self, timeframe: str, count: int) -> pd.DataFrame:
        """Most recent CLOSED bars (start_pos=1 skips the still-forming bar)."""
        tf = getattr(self.mt5, TF_ATTR[timeframe])
        rates = self.mt5.copy_rates_from_pos(self.symbol, tf, 1, count)
        if rates is None or len(rates) == 0:
            raise MT5Error(f"copy_rates_from_pos returned nothing: {self.mt5.last_error()}")
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")  # broker server time, like the CSV exports
        return prepare_bars(df, timeframe)

    def history(self, timeframe: str, date_from, date_to) -> pd.DataFrame:
        tf = getattr(self.mt5, TF_ATTR[timeframe])
        rates = self.mt5.copy_rates_range(self.symbol, tf, date_from, date_to)
        if rates is None:
            raise MT5Error(f"copy_rates_range failed: {self.mt5.last_error()}")
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        return prepare_bars(df, timeframe)

    def tick(self):
        return self.mt5.symbol_info_tick(self.symbol)

    def account(self):
        return self.mt5.account_info()

    def is_demo(self) -> bool:
        return int(self.account().trade_mode) == int(getattr(self.mt5, "ACCOUNT_TRADE_MODE_DEMO", 0))

    def positions(self) -> list:
        return [p for p in (self.mt5.positions_get(symbol=self.symbol) or ()) if p.magic == self.magic]

    # --------------------------------------------------------------- orders
    def _filling_mode(self) -> int:
        mode = int(getattr(self.mt5.symbol_info(self.symbol), "filling_mode", 0) or 0)
        if mode & 1:
            return self.mt5.ORDER_FILLING_FOK
        if mode & 2:
            return self.mt5.ORDER_FILLING_IOC
        return self.mt5.ORDER_FILLING_RETURN

    def _send(self, request: dict) -> OrderResult:
        result = self.mt5.order_send(request)
        if result is None:
            return OrderResult(False, -1, str(self.mt5.last_error()))
        ok = result.retcode in (self.mt5.TRADE_RETCODE_DONE, getattr(self.mt5, "TRADE_RETCODE_PLACED", -99))
        return OrderResult(ok, int(result.retcode), str(result.comment), int(getattr(result, "order", 0) or 0),
                           float(getattr(result, "price", 0.0) or 0.0), float(getattr(result, "volume", 0.0) or 0.0))

    def trading_allowed(self) -> tuple[bool, str]:
        term, acct = self.mt5.terminal_info(), self.mt5.account_info()
        if term is not None and getattr(term, "trade_allowed", True) is False:
            return False, "algo trading disabled in the MT5 terminal (enable 'Algo Trading')"
        if acct is not None and getattr(acct, "trade_allowed", True) is False:
            return False, "trading not allowed on this account"
        return True, ""

    def min_stop_distance(self) -> float:
        info = self.mt5.symbol_info(self.symbol)
        return float(getattr(info, "trade_stops_level", 0) or 0) * float(info.point)

    def build_market_request(self, direction: str, lots: float, sl: float, tp: float, comment: str) -> dict:
        tick = self.tick()
        long = direction == "long"
        return {
            "action": self.mt5.TRADE_ACTION_DEAL, "symbol": self.symbol, "volume": float(lots),
            "type": self.mt5.ORDER_TYPE_BUY if long else self.mt5.ORDER_TYPE_SELL,
            "price": float(tick.ask if long else tick.bid), "sl": float(sl), "tp": float(tp),
            "deviation": self.deviation, "magic": self.magic, "comment": comment[:31],
            "type_time": self.mt5.ORDER_TIME_GTC, "type_filling": self._filling_mode(),
        }

    def check_request(self, request: dict) -> tuple[bool, str]:
        """Broker-side pre-validation (margin, stops, volume) without placing anything."""
        check = getattr(self.mt5, "order_check", None)
        if check is None:
            return True, "order_check unavailable"
        result = check(request)
        if result is None:
            return False, f"order_check failed: {self.mt5.last_error()}"
        if int(result.retcode) not in (0, int(self.mt5.TRADE_RETCODE_DONE)):
            return False, f"order_check retcode {result.retcode}: {getattr(result, 'comment', '')}"
        return True, "ok"

    def send_request(self, request: dict) -> OrderResult:
        return self._send(request)

    def market_order(self, direction: str, lots: float, sl: float, tp: float, comment: str = "harmonic") -> OrderResult:
        return self._send(self.build_market_request(direction, lots, sl, tp, comment))

    def modify_sltp(self, position, sl: float, tp: float) -> OrderResult:
        request = {"action": self.mt5.TRADE_ACTION_SLTP, "symbol": self.symbol, "position": int(position.ticket),
                   "sl": float(sl), "tp": float(tp), "magic": self.magic}
        return self._send(request)

    def closing_deals(self, position_ticket: int) -> list:
        getter = getattr(self.mt5, "history_deals_get", None)
        if getter is None:
            return []
        deals = getter(position=int(position_ticket)) or ()
        return [d for d in deals if getattr(d, "entry", None) == getattr(self.mt5, "DEAL_ENTRY_OUT", 1)]

    def close_position(self, position, comment: str = "close") -> OrderResult:
        tick = self.tick()
        is_buy = position.type == self.mt5.POSITION_TYPE_BUY
        request = {
            "action": self.mt5.TRADE_ACTION_DEAL, "symbol": self.symbol, "volume": float(position.volume),
            "type": self.mt5.ORDER_TYPE_SELL if is_buy else self.mt5.ORDER_TYPE_BUY,
            "position": int(position.ticket), "price": float(tick.bid if is_buy else tick.ask),
            "deviation": self.deviation, "magic": self.magic, "comment": comment[:31],
            "type_time": self.mt5.ORDER_TIME_GTC, "type_filling": self._filling_mode(),
        }
        return self._send(request)
