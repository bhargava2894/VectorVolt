from __future__ import annotations
import pandas as pd
import config
from vectorvolt.indicators.calculator import supertrend, atr
from vectorvolt.strategy.base import Signal

_ST_PERIOD = 10
_ST_MULT = 3.0


def generate(df: pd.DataFrame, symbol: str, regime: str) -> Signal | None:
    """
    Supertrend strategy on 15-min candles.
    BUY signal: Supertrend flips from bearish (-1) to bullish (+1) on current candle.
    SELL signal: Supertrend flips from bullish (+1) to bearish (-1).
    Stop = Supertrend line. Target = 2x distance from entry to stop.
    """
    if len(df) < _ST_PERIOD + 5:
        return None

    st, direction = supertrend(df, period=_ST_PERIOD, multiplier=_ST_MULT)

    if len(direction) < 2:
        return None

    prev_dir = int(direction.iloc[-2])
    curr_dir = int(direction.iloc[-1])

    # No flip — no signal
    if prev_dir == curr_dir:
        return None

    close = float(df["close"].iloc[-1])
    st_level = float(st.iloc[-1])
    risk = abs(close - st_level)

    # Minimum risk filter: at least 0.2% of price
    if risk / close < 0.002:
        return None

    if curr_dir == 1:  # flipped bullish
        return Signal(
            strategy="Supertrend",
            symbol=symbol,
            side="LONG",
            entry_price=close,
            stop=st_level,
            target=close + risk * 2.0,
            raw_strength=risk / close,
        )

    if curr_dir == -1:  # flipped bearish
        return Signal(
            strategy="Supertrend",
            symbol=symbol,
            side="SHORT",
            entry_price=close,
            stop=st_level,
            target=close - risk * 2.0,
            raw_strength=risk / close,
        )

    return None
