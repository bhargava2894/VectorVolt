from __future__ import annotations
import random as _random_module
import numpy as np
import config


def random() -> float:
    """Thin wrapper so tests can patch 'vectorvolt.execution.simulator.random'."""
    return _random_module.random()


def _slippage(atr_pct: float, volume_ratio: float, hour: int, is_spike: bool) -> float:
    """Context-dependent jump-diffusion slippage as a fraction of price."""
    p_jump = 0.02
    if atr_pct > 0.015:
        p_jump *= 3.0
    elif atr_pct > 0.008:
        p_jump *= 1.5
    if volume_ratio > 3.0:
        p_jump *= 2.0
    if hour in (9, 15):
        p_jump *= 2.0
    p_jump = min(p_jump, 0.30)

    r = random()
    normal_boundary = (1.0 - p_jump) * 0.92
    elevated_boundary = 1.0 - p_jump

    if r < normal_boundary:
        slip = abs(np.random.normal(config.SLIPPAGE_NORMAL_MEAN, config.SLIPPAGE_NORMAL_STD))
    elif r < elevated_boundary:
        slip = _random_module.uniform(0.003, 0.010)
    else:
        slip = _random_module.uniform(0.015, 0.050)

    return slip * 1.4 if is_spike else slip


def simulate_fill(
    price: float,
    side: str,
    qty: int,
    atr_pct: float,
    volume_ratio: float,
    hour: int,
    is_spike: bool,
    is_exit: bool = False,
    stop_price: float | None = None,
    next_open: float | None = None,
) -> float:
    """
    Returns actual fill price after slippage.
    Gap-through: if next_open breaches stop_price on exit, fills at next_open.
    """
    if is_exit and stop_price is not None and next_open is not None:
        if side == "LONG" and next_open <= stop_price:
            return next_open
        if side == "SHORT" and next_open >= stop_price:
            return next_open

    slip = _slippage(atr_pct, volume_ratio, hour, is_spike)
    if side == "LONG":
        return price * (1.0 + slip)
    return price * (1.0 - slip)


def round_trip_cost(price: float, qty: int) -> float:
    """Total brokerage + STT for one complete round-trip trade."""
    brokerage = config.BROKERAGE_FLAT * 2
    stt = config.STT_RATE * price * qty
    return brokerage + stt
