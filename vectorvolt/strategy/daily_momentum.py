from __future__ import annotations
import pandas as pd
from vectorvolt.strategy.base import Signal

_BREAKOUT_DAYS = 52 * 5   # ~52 week high (trading days)
_VOL_CONFIRM = 1.5        # volume must be 1.5x 20-day average
_RSI_MAX = 75             # not overbought
_TRAIL_STOP_PCT = 0.04    # 4% trailing stop (daily candles need more room)
_TARGET_PCT = 0.12        # 12% target (swing trade over days/weeks)


def generate(df: pd.DataFrame, symbol: str, regime: str) -> Signal | None:
    """
    52-week High Momentum Breakout on DAILY candles.
    Buy when price closes at new 52-week high with above-average volume.
    Stop: 4% below entry. Target: 12% above entry.
    This is the most documented profitable NSE equity strategy.
    """
    if len(df) < _BREAKOUT_DAYS + 21:
        return None

    close = float(df["close"].iloc[-1])
    prev_close = float(df["close"].iloc[-2])

    # 52-week high of previous candles (exclude today)
    high_52w = float(df["high"].iloc[-_BREAKOUT_DAYS:-1].max())

    # Today closes at new 52-week high
    if close <= high_52w:
        return None

    # Volume confirmation: today's volume > 1.5x 20-day avg
    vol_today = float(df["volume"].iloc[-1])
    vol_avg = float(df["volume"].iloc[-21:-1].mean())
    if vol_avg <= 0 or vol_today < _VOL_CONFIRM * vol_avg:
        return None

    # Avoid chasing: price shouldn't have already moved more than 3% today
    if prev_close > 0 and (close - prev_close) / prev_close > 0.03:
        return None

    stop = close * (1.0 - _TRAIL_STOP_PCT)
    target = close * (1.0 + _TARGET_PCT)

    return Signal(
        strategy="MomBreak52W",
        symbol=symbol,
        side="LONG",
        entry_price=close,
        stop=stop,
        target=target,
        raw_strength=vol_today / vol_avg,
    )
