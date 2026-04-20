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


def rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(span=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(span=period, adjust=False).mean()
    rs = gain / loss.replace(0, float("inf"))
    return 100 - (100 / (1 + rs))


def trend_ema(df: pd.DataFrame, period: int = 50) -> pd.Series:
    return df["close"].ewm(span=period, adjust=False).mean()


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_pc = (df["high"] - df["close"].shift(1)).abs()
    low_pc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_pc, low_pc], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> tuple[pd.Series, pd.Series]:
    """
    Returns (supertrend_line, direction) where direction is +1 (bullish) or -1 (bearish).
    Signal to BUY when direction flips from -1 to +1, SELL when flips from +1 to -1.
    """
    atr_vals = atr(df, period)
    hl2 = (df["high"] + df["low"]) / 2.0

    basic_upper = hl2 + multiplier * atr_vals
    basic_lower = hl2 - multiplier * atr_vals

    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()
    st = pd.Series(index=df.index, dtype=float)
    direction = pd.Series(index=df.index, dtype=int)

    for i in range(len(df)):
        if i == 0:
            final_upper.iloc[i] = basic_upper.iloc[i]
            final_lower.iloc[i] = basic_lower.iloc[i]
            direction.iloc[i] = 1
            st.iloc[i] = final_lower.iloc[i]
            continue

        fu = basic_upper.iloc[i] if (basic_upper.iloc[i] < final_upper.iloc[i - 1] or
                                      df["close"].iloc[i - 1] > final_upper.iloc[i - 1]) else final_upper.iloc[i - 1]
        fl = basic_lower.iloc[i] if (basic_lower.iloc[i] > final_lower.iloc[i - 1] or
                                      df["close"].iloc[i - 1] < final_lower.iloc[i - 1]) else final_lower.iloc[i - 1]
        final_upper.iloc[i] = fu
        final_lower.iloc[i] = fl

        prev_dir = direction.iloc[i - 1]
        close = df["close"].iloc[i]
        if prev_dir == -1 and close > fu:
            direction.iloc[i] = 1
        elif prev_dir == 1 and close < fl:
            direction.iloc[i] = -1
        else:
            direction.iloc[i] = prev_dir

        st.iloc[i] = fl if direction.iloc[i] == 1 else fu

    return st, direction


def resample_15min(df: pd.DataFrame) -> pd.DataFrame:
    """Resample 5-min OHLCV data to 15-min bars."""
    resampled = df.resample("15min").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }).dropna()
    return resampled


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
