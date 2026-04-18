from __future__ import annotations
import pandas as pd
import config
from vectorvolt.indicators.calculator import ema, volume_spike
from vectorvolt.strategy.base import Signal


def generate(df: pd.DataFrame, symbol: str, regime: str) -> Signal | None:
    """
    9/21 EMA crossover with volume spike confirmation.
    Disabled in LOW_VOL regime (crossovers whipsaw in flat markets).
    """
    if regime == "LOW_VOL":
        return None
    if len(df) < config.EMA_SLOW + 2:
        return None

    fast = ema(df, config.EMA_FAST)
    slow = ema(df, config.EMA_SLOW)

    prev_fast, prev_slow = float(fast.iloc[-2]), float(slow.iloc[-2])
    curr_fast, curr_slow = float(fast.iloc[-1]), float(slow.iloc[-1])

    if not volume_spike(df):
        return None

    close = float(df["close"].iloc[-1])

    if prev_fast <= prev_slow and curr_fast > curr_slow:
        return Signal(
            strategy="EMA", symbol=symbol, side="LONG",
            entry_price=close,
            stop=close * (1.0 - config.STOP_PCT),
            target=close * (1.0 + config.TARGET_PCT),
            raw_strength=abs(curr_fast - curr_slow) / close,
        )

    if prev_fast >= prev_slow and curr_fast < curr_slow:
        return Signal(
            strategy="EMA", symbol=symbol, side="SHORT",
            entry_price=close,
            stop=close * (1.0 + config.STOP_PCT),
            target=close * (1.0 - config.TARGET_PCT),
            raw_strength=abs(curr_fast - curr_slow) / close,
        )

    return None
