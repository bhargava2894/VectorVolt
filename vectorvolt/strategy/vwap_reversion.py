from __future__ import annotations
import pandas as pd
import config
from vectorvolt.indicators.calculator import vwap, atr, rsi
from vectorvolt.strategy.base import Signal

_ATR_BAND = 1.2      # price must be this many ATRs away from VWAP
_RSI_LONG = 38       # oversold threshold for long entry
_RSI_SHORT = 62      # overbought threshold for short entry
_RR = 2.0            # reward:risk ratio


def generate(df: pd.DataFrame, symbol: str, regime: str) -> Signal | None:
    """
    VWAP Mean Reversion:
    - LONG when price drops >1.2 ATR below VWAP AND RSI oversold (<38)
    - SHORT when price rises >1.2 ATR above VWAP AND RSI overbought (>62)
    Stop = 1 ATR beyond entry. Target = VWAP (natural mean reversion target).
    Only trades between 10:00–14:00 to avoid open/close volatility.
    """
    if len(df) < 30:
        return None

    hour = df.index[-1].hour if hasattr(df.index[-1], "hour") else 11
    if hour < 10 or hour >= 14:
        return None

    close = float(df["close"].iloc[-1])
    vwap_val = float(vwap(df).iloc[-1])
    atr_val = float(atr(df, 14).iloc[-1])
    curr_rsi = float(rsi(df, 14).iloc[-1])

    if atr_val <= 0:
        return None

    deviation = close - vwap_val
    band = _ATR_BAND * atr_val

    # LONG: price well below VWAP, RSI oversold → expect bounce to VWAP
    if deviation < -band and curr_rsi < _RSI_LONG:
        stop = close - atr_val          # stop 1 ATR below entry
        target = vwap_val               # target is VWAP
        risk = close - stop
        if risk <= 0 or (target - close) < risk * 0.5:
            return None                 # skip if VWAP too close
        return Signal(
            strategy="VWAP-Rev",
            symbol=symbol,
            side="LONG",
            entry_price=close,
            stop=stop,
            target=target,
            raw_strength=abs(deviation) / atr_val,
        )

    # SHORT: price well above VWAP, RSI overbought → expect drop to VWAP
    if deviation > band and curr_rsi > _RSI_SHORT:
        stop = close + atr_val
        target = vwap_val
        risk = stop - close
        if risk <= 0 or (close - target) < risk * 0.5:
            return None
        return Signal(
            strategy="VWAP-Rev",
            symbol=symbol,
            side="SHORT",
            entry_price=close,
            stop=stop,
            target=target,
            raw_strength=abs(deviation) / atr_val,
        )

    return None
