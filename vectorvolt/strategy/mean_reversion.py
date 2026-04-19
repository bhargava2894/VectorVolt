from __future__ import annotations
import pandas as pd
import config
from vectorvolt.indicators.calculator import vwap, volume_spike, momentum_slope
from vectorvolt.strategy.base import Signal


def generate(df: pd.DataFrame, symbol: str, regime: str) -> Signal | None:
    """
    Returns LONG/SHORT Signal if all mean-reversion conditions hold, else None.
    Disabled in HIGH_VOL regime (trending market invalidates mean reversion).
    """
    if regime == "HIGH_VOL":
        return None
    if len(df) < config.VOLUME_SPIKE_WINDOW + config.MOMENTUM_CANDLES + 2:
        return None

    current_vwap = vwap(df).iloc[-1]
    close = float(df["close"].iloc[-1])

    if not volume_spike(df):
        return None

    slopes = momentum_slope(df, n=config.MOMENTUM_CANDLES)
    long_dev = (current_vwap - close) / current_vwap
    short_dev = (close - current_vwap) / current_vwap

    if long_dev >= 0.015:
        if all(s < 0 for s in slopes) and _is_slowing(slopes):
            return Signal(
                strategy="MeanRev", symbol=symbol, side="LONG",
                entry_price=close,
                stop=close * (1.0 - config.STOP_PCT),
                target=close * (1.0 + config.TARGET_PCT),
                raw_strength=long_dev,
            )

    if short_dev >= 0.015:
        if all(s > 0 for s in slopes) and _is_slowing(slopes):
            return Signal(
                strategy="MeanRev", symbol=symbol, side="SHORT",
                entry_price=close,
                stop=close * (1.0 + config.STOP_PCT),
                target=close * (1.0 - config.TARGET_PCT),
                raw_strength=short_dev,
            )

    return None


def _is_slowing(slopes: list[float]) -> bool:
    """True if magnitudes of consecutive slopes are strictly decreasing (oldest first)."""
    magnitudes = [abs(s) for s in slopes]
    return all(magnitudes[i] > magnitudes[i + 1] for i in range(len(magnitudes) - 1))
