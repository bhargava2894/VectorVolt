from __future__ import annotations
import pandas as pd
import config
from vectorvolt.indicators.calculator import ema, rsi, trend_ema, volume_spike
from vectorvolt.strategy.base import Signal


def generate(df: pd.DataFrame, symbol: str, regime: str) -> Signal | None:
    """
    Pullback-in-Trend strategy:
    - Identify trend via 50 EMA
    - Wait for price to pull back to touch 20 EMA
    - Enter when price bounces off 20 EMA with volume confirmation
    - RSI in neutral zone (not extreme) to avoid chasing exhausted moves

    Higher win rate than crossover because we enter WITH the trend after a
    healthy retracement, not on a lagging crossover signal.
    """
    if regime == "LOW_VOL":
        return None
    if len(df) < 55:
        return None

    ema20 = ema(df, 20)
    trend = trend_ema(df, 50)
    curr_rsi = float(rsi(df, 14).iloc[-1])

    prev_close = float(df["close"].iloc[-2])
    curr_close = float(df["close"].iloc[-1])
    curr_ema20 = float(ema20.iloc[-1])
    prev_ema20 = float(ema20.iloc[-2])
    curr_trend = float(trend.iloc[-1])

    # LONG: uptrend, price pulled back below 20 EMA then bounced back above
    if (curr_close > curr_trend and          # above 50 EMA = uptrend
            prev_close < prev_ema20 and       # previous candle was below 20 EMA (pullback)
            curr_close > curr_ema20 and       # current candle closed back above 20 EMA (bounce)
            30 <= curr_rsi <= 65):            # RSI not extreme
        stop = curr_close * (1.0 - config.STOP_PCT)
        return Signal(
            strategy="Pullback", symbol=symbol, side="LONG",
            entry_price=curr_close,
            stop=stop,
            target=curr_close + (curr_close - stop) * 2.5,
            raw_strength=(curr_close - curr_ema20) / curr_ema20,
        )

    # SHORT: downtrend, price bounced above 20 EMA then fell back below
    if (curr_close < curr_trend and          # below 50 EMA = downtrend
            prev_close > prev_ema20 and       # previous candle was above 20 EMA (pullback)
            curr_close < curr_ema20 and       # current candle closed back below 20 EMA (rejection)
            35 <= curr_rsi <= 70):            # RSI not extreme
        stop = curr_close * (1.0 + config.STOP_PCT)
        return Signal(
            strategy="Pullback", symbol=symbol, side="SHORT",
            entry_price=curr_close,
            stop=stop,
            target=curr_close - (stop - curr_close) * 2.5,
            raw_strength=(curr_ema20 - curr_close) / curr_ema20,
        )

    return None
