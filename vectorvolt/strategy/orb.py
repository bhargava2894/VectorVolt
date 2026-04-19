from __future__ import annotations
import pandas as pd
import config
from vectorvolt.indicators.calculator import volume_spike
from vectorvolt.strategy.base import Signal


def generate(df: pd.DataFrame, symbol: str, regime: str) -> Signal | None:
    """
    Opening Range Breakout on the first ORB_CANDLES (30 min) candles.
    Disabled in LOW_VOL (no clean range) and HIGH_VOL (too noisy) regimes.
    """
    if regime in ("LOW_VOL", "HIGH_VOL"):
        return None
    if len(df) <= config.ORB_CANDLES:
        return None

    orb_high = float(df["high"].iloc[:config.ORB_CANDLES].max())
    orb_low = float(df["low"].iloc[:config.ORB_CANDLES].min())
    orb_range = orb_high - orb_low
    if orb_range <= 0:
        return None

    close = float(df["close"].iloc[-1])
    if not volume_spike(df):
        return None

    orb_mid = (orb_high + orb_low) / 2.0

    if close > orb_high:
        return Signal(
            strategy="ORB", symbol=symbol, side="LONG",
            entry_price=close,
            stop=orb_mid,
            target=close + orb_range * 1.5,
            raw_strength=(close - orb_high) / orb_range,
        )

    if close < orb_low:
        return Signal(
            strategy="ORB", symbol=symbol, side="SHORT",
            entry_price=close,
            stop=orb_mid,
            target=close - orb_range * 1.5,
            raw_strength=(orb_low - close) / orb_range,
        )

    return None
