from __future__ import annotations
import numpy as np
import pandas as pd
from vectorvolt.strategy.ema_crossover import generate


def make_crossover_df(direction: str) -> pd.DataFrame:
    """
    Build 70 candles where EMA9 crosses EMA21 exactly at the last candle.
    Pattern: 60 flat + 9 directional drift (EMA9 diverges from EMA21) + 1 spike candle.
    The spike is large enough to pull EMA9 across EMA21 at candle[-1]
    but at candle[-2] EMA9 is still on the wrong side.
    """
    n = 70
    dates = pd.date_range("2026-04-19 09:15", periods=n, freq="5min")

    if direction == "LONG":
        # 60 flat at 200, 9 declining (EMA9 < EMA21), last candle spike up to 250
        flat = np.full(60, 200.0)
        drift = np.linspace(200.0, 170.0, 9)
        spike = np.array([250.0])
    else:
        # 60 flat at 200, 9 rising (EMA9 > EMA21), last candle spike down to 150
        flat = np.full(60, 200.0)
        drift = np.linspace(200.0, 230.0, 9)
        spike = np.array([150.0])

    closes = np.concatenate([flat, drift, spike])
    highs = closes + 2.0
    lows = closes - 2.0
    volumes = np.full(n, 10_000.0)
    volumes[-1] = 25_000.0
    return pd.DataFrame(
        {"open": closes, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=dates,
    )


def test_ema_crossover_long():
    df = make_crossover_df("LONG")
    signal = generate(df, symbol="TCS", regime="NORMAL")
    assert signal is not None
    assert signal.side == "LONG"
    assert signal.strategy == "EMA"


def test_ema_crossover_short():
    df = make_crossover_df("SHORT")
    signal = generate(df, symbol="TCS", regime="NORMAL")
    assert signal is not None
    assert signal.side == "SHORT"


def test_ema_crossover_disabled_in_low_vol():
    assert generate(make_crossover_df("LONG"), symbol="TCS", regime="LOW_VOL") is None


def test_ema_no_signal_without_spike():
    df = make_crossover_df("LONG")
    df["volume"] = 10_000.0
    assert generate(df, symbol="TCS", regime="NORMAL") is None
