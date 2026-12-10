"""Contract specification. Backtests use these defaults; the live bot overrides
them with the broker's real values from ``mt5.symbol_info``."""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True, slots=True)
class InstrumentSpec:
    symbol: str = "XAUUSD"
    contract_size: float = 100.0   # troy ounces per 1.0 lot
    point: float = 0.01            # price increment; MT5 "spread" column is in points
    digits: int = 2
    volume_min: float = 0.01
    volume_step: float = 0.01
    volume_max: float = 50.0
    leverage: float = 100.0        # used for the backtest margin check only

    def with_overrides(self, **kwargs) -> "InstrumentSpec":
        return replace(self, **{k: v for k, v in kwargs.items() if v is not None})

    def round_price(self, price: float) -> float:
        return round(price, self.digits)


XAUUSD = InstrumentSpec()
