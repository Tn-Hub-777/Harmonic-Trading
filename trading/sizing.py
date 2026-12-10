"""Position sizing in broker lots (ml4t position-sizing)."""
from __future__ import annotations

import math

from .instrument import InstrumentSpec


def floor_to_step(value: float, step: float) -> float:
    steps = math.floor(value / step + 1e-9)
    return round(steps * step, 8)


def lots_for_risk(
    equity: float,
    risk_fraction: float,
    stop_distance: float,
    spec: InstrumentSpec,
    price: float | None = None,
    max_margin_fraction: float = 0.5,
    value_per_price_unit_per_lot: float | None = None,
) -> float:
    """Lots such that hitting the stop loses about ``risk_fraction`` of equity.

    Returns 0.0 when the correct size is below the broker minimum - the trade must be
    skipped, never rounded up (rounding up silently multiplies risk on small accounts).
    """
    if equity <= 0 or stop_distance <= 0 or risk_fraction <= 0:
        return 0.0
    per_lot = value_per_price_unit_per_lot or spec.contract_size  # USD per 1.0 price move per lot
    raw = (equity * risk_fraction) / (stop_distance * per_lot)
    lots = min(floor_to_step(raw, spec.volume_step), spec.volume_max)
    if price is not None and spec.leverage > 0:
        max_by_margin = floor_to_step(equity * max_margin_fraction * spec.leverage / (price * spec.contract_size),
                                      spec.volume_step)
        lots = min(lots, max_by_margin)
    return lots if lots >= spec.volume_min - 1e-9 else 0.0
