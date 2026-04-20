from __future__ import annotations
import pandas as pd
import config
from vectorvolt.indicators.calculator import ema, volume_spike, rsi, trend_ema
from vectorvolt.strategy.base import Signal


def generate(df: pd.DataFrame, symbol: str, regime: str) -> Signal | None:
    """
    9/21 EMA crossover with trend alignment and RSI filter.
    Only trades in direction of 50 EMA trend. Disabled in LOW_VOL.
    """
    if regime == "LOW_VOL":
        return None
    if len(df) < 52:
        return None

    fast = ema(df, config.EMA_FAST)
    slow = ema(df, config.EMA_SLOW)
    trend = trend_ema(df, 50)
    curr_rsi = float(rsi(df, 14).iloc[-1])

    prev_fast, prev_slow = float(fast.iloc[-2]), float(slow.iloc[-2])
    curr_fast, curr_slow = float(fast.iloc[-1]), float(slow.iloc[-1])
    curr_trend = float(trend.iloc[-1])
    close = float(df["close"].iloc[-1])

    if not volume_spike(df):
        return None

    if prev_fast <= prev_slow and curr_fast > curr_slow:
        if close > curr_trend and curr_rsi < 60:
            return Signal(
                strategy="EMA", symbol=symbol, side="LONG",
                entry_price=close,
                stop=close * (1.0 - config.STOP_PCT),
                target=close * (1.0 + config.TARGET_PCT),
                raw_strength=abs(curr_fast - curr_slow) / close,
            )

    if prev_fast >= prev_slow and curr_fast < curr_slow:
        if close < curr_trend and curr_rsi > 40:
            return Signal(
                strategy="EMA", symbol=symbol, side="SHORT",
                entry_price=close,
                stop=close * (1.0 + config.STOP_PCT),
                target=close * (1.0 - config.TARGET_PCT),
                raw_strength=abs(curr_fast - curr_slow) / close,
            )

    return None
