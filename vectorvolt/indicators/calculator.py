from __future__ import annotations
import numpy as np
import pandas as pd
import config


def vwap(df: pd.DataFrame) -> pd.Series:
    """Cumulative intraday VWAP using typical price."""
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    cum_tp_vol = (typical * df["volume"]).cumsum()
    cum_vol = df["volume"].cumsum()
    return cum_tp_vol / cum_vol


def volume_spike(df: pd.DataFrame) -> bool:
    """True if latest candle volume > VOLUME_SPIKE_MULT x rolling mean of prior VOLUME_SPIKE_WINDOW candles."""
    if len(df) < config.VOLUME_SPIKE_WINDOW + 1:
        return False
    rolling_mean = df["volume"].iloc[-(config.VOLUME_SPIKE_WINDOW + 1):-1].mean()
    return bool(float(df["volume"].iloc[-1]) > config.VOLUME_SPIKE_MULT * rolling_mean)


def momentum_slope(df: pd.DataFrame, n: int = 3) -> list[float]:
    """
    Returns list of n consecutive 1-candle price differences (oldest first).
    Positive = price rose, negative = price fell.
    Used to detect slowing momentum: magnitudes decrease over consecutive candles.
    """
    if len(df) < n + 1:
        return [0.0] * n
    slopes = []
    for i in range(n, 0, -1):
        y = df["close"].iloc[-i - 1: -i + 1 if -i + 1 != 0 else None].values
        if len(y) < 2:
            slopes.append(0.0)
        else:
            slopes.append(float(y[-1] - y[0]))
    return slopes


def ema(df: pd.DataFrame, period: int) -> pd.Series:
    return df["close"].ewm(span=period, adjust=False).mean()


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_pc = (df["high"] - df["close"].shift(1)).abs()
    low_pc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_pc, low_pc], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def detect_regime(df: pd.DataFrame, idx: int) -> str:
    """
    Rolling ATR percentile rank over REGIME_LOOKBACK_DAYS using only df[:idx+1].
    Returns 'LOW_VOL', 'NORMAL', or 'HIGH_VOL'.
    """
    candles_per_day = 78
    lookback = config.REGIME_LOOKBACK_DAYS * candles_per_day
    start = max(0, idx - lookback)
    hist = df.iloc[start: idx + 1]

    if len(hist) < 15:
        return "NORMAL"

    atr_series = atr(hist, period=14).dropna()
    if atr_series.empty:
        return "NORMAL"

    current_atr = atr_series.iloc[-1]
    pct_rank = float((atr_series < current_atr).mean())

    if pct_rank > 0.70:
        return "HIGH_VOL"
    if pct_rank < 0.30:
        return "LOW_VOL"
    return "NORMAL"
