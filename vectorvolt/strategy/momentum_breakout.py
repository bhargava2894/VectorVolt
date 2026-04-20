from __future__ import annotations
import pandas as pd
import config
from vectorvolt.indicators.calculator import rsi, atr
from vectorvolt.strategy.base import Signal

_LOOKBACK = 5   # days = ~390 candles
_CANDLES_PER_DAY = 78


def generate(df: pd.DataFrame, symbol: str, regime: str) -> Signal | None:
    """
    Momentum Breakout: stock closes above its 5-day high with strong volume.
    Simple, event-driven, doesn't rely on lagging crossovers.
    """
    candles_needed = _LOOKBACK * _CANDLES_PER_DAY + 21
    if len(df) < candles_needed:
        return None

    close = float(df["close"].iloc[-1])
    high_5d = float(df["high"].iloc[-candles_needed:-1].max())
    low_5d = float(df["low"].iloc[-candles_needed:-1].min())

    curr_rsi = float(rsi(df, 14).iloc[-1])

    # Volume: current candle vs 20-candle average
    vol_now = float(df["volume"].iloc[-1])
    vol_avg = float(df["volume"].iloc[-21:-1].mean())
    vol_ratio = vol_now / vol_avg if vol_avg > 0 else 0

    # LONG breakout: close above 5-day high, strong volume, RSI not overbought
    if close > high_5d and vol_ratio >= 1.5 and curr_rsi < 72:
        stop = low_5d
        risk = close - stop
        if risk <= 0 or risk / close > 0.05:  # skip if stop too far (>5%)
            return None
        return Signal(
            strategy="MomBreak", symbol=symbol, side="LONG",
            entry_price=close,
            stop=stop,
            target=close + risk * 2.0,  # 1:2 R/R
            raw_strength=vol_ratio,
        )

    # SHORT breakdown: close below 5-day low, strong volume, RSI not oversold
    if close < low_5d and vol_ratio >= 1.5 and curr_rsi > 28:
        stop = high_5d
        risk = stop - close
        if risk <= 0 or risk / close > 0.05:
            return None
        return Signal(
            strategy="MomBreak", symbol=symbol, side="SHORT",
            entry_price=close,
            stop=stop,
            target=close - risk * 2.0,
            raw_strength=vol_ratio,
        )

    return None
