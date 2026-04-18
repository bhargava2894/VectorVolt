from __future__ import annotations
import numpy as np
import pandas as pd
from vectorvolt.strategy.orb import generate


def make_orb_df(breakout_side: str) -> pd.DataFrame:
    # Need 21+ candles for volume_spike (VOLUME_SPIKE_WINDOW=20)
    n = 25
    dates = pd.date_range("2026-04-19 09:15", periods=n, freq="5min")
    closes = np.full(n, 105.0)
    highs = np.full(n, 110.0)
    lows = np.full(n, 100.0)
    volumes = np.full(n, 10_000.0)

    if breakout_side == "LONG":
        closes[-1] = 112.0
        highs[-1] = 113.0
        volumes[-1] = 25_000.0
    else:
        closes[-1] = 98.0
        lows[-1] = 97.0
        volumes[-1] = 25_000.0

    return pd.DataFrame(
        {"open": closes, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=dates,
    )


def test_orb_long_signal():
    df = make_orb_df("LONG")
    signal = generate(df, symbol="INFY", regime="NORMAL")
    assert signal is not None
    assert signal.side == "LONG"
    assert signal.strategy == "ORB"


def test_orb_short_signal():
    df = make_orb_df("SHORT")
    signal = generate(df, symbol="INFY", regime="NORMAL")
    assert signal is not None
    assert signal.side == "SHORT"


def test_orb_disabled_in_low_vol():
    assert generate(make_orb_df("LONG"), symbol="INFY", regime="LOW_VOL") is None


def test_orb_disabled_in_high_vol():
    assert generate(make_orb_df("LONG"), symbol="INFY", regime="HIGH_VOL") is None


def test_orb_no_signal_before_range_established():
    dates = pd.date_range("2026-04-19 09:15", periods=5, freq="5min")
    df = pd.DataFrame(
        {"open": [100.0]*5, "high": [110.0]*5, "low": [100.0]*5,
         "close": [105.0]*5, "volume": [10_000.0]*5},
        index=dates,
    )
    assert generate(df, symbol="INFY", regime="NORMAL") is None
