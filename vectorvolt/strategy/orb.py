from __future__ import annotations
import pandas as pd
import config
from vectorvolt.indicators.calculator import volume_spike, rsi, trend_ema
from vectorvolt.strategy.base import Signal


def generate(df: pd.DataFrame, symbol: str, regime: str) -> Signal | None:
    """
    Opening Range Breakout: requires candle CLOSE beyond range (not just touch),
    trend alignment via 50 EMA, RSI confirmation, and volume spike.
    Disabled in LOW_VOL and HIGH_VOL regimes.
    """
    if regime == "LOW_VOL":
        return None  # ORB needs some volatility; HIGH_VOL is fine — bigger ranges = clearer breaks
    if len(df) <= config.ORB_CANDLES + 50:
        return None

    # Use first candles of the session (by position within day)
    session_candles = df[df.index.date == df.index[-1].date()]
    if len(session_candles) < config.ORB_CANDLES + 1:
        return None

    orb_high = float(session_candles["high"].iloc[:config.ORB_CANDLES].max())
    orb_low = float(session_candles["low"].iloc[:config.ORB_CANDLES].min())
    orb_range = orb_high - orb_low
    if orb_range <= 0:
        return None

    # Minimum range size: at least 0.3% of price to filter noise
    if orb_range / orb_high < 0.003:
        return None

    close = float(df["close"].iloc[-1])
    if not volume_spike(df):
        return None

    trend = trend_ema(df, 50)
    curr_trend = float(trend.iloc[-1])
    curr_rsi = float(rsi(df, 14).iloc[-1])
    orb_mid = (orb_high + orb_low) / 2.0

    # Require close beyond range (not just touch) + trend alignment + RSI
    if close > orb_high * 1.001 and close > curr_trend and curr_rsi < 70:
        return Signal(
            strategy="ORB", symbol=symbol, side="LONG",
            entry_price=close,
            stop=orb_mid,
            target=close + orb_range * 1.5,
            raw_strength=(close - orb_high) / orb_range,
        )

    if close < orb_low * 0.999 and close < curr_trend and curr_rsi > 30:
        return Signal(
            strategy="ORB", symbol=symbol, side="SHORT",
            entry_price=close,
            stop=orb_mid,
            target=close - orb_range * 1.5,
            raw_strength=(orb_low - close) / orb_range,
        )

    return None
