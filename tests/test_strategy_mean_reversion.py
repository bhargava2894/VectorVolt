from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from vectorvolt.strategy.mean_reversion import generate


def make_mr_df(n: int = 30) -> pd.DataFrame:
    """Build a DataFrame where last candle is >1.5% below VWAP with slowing bearish momentum."""
    base = 2000.0
    closes = np.full(n, base, dtype=float)
    # Last 4 candles: slowing bearish momentum
    closes[-4] = base
    closes[-3] = base - 10.0
    closes[-2] = base - 18.0
    closes[-1] = base - 24.0  # slopes: -10, -8, -6

    # Shift first candle up to make VWAP ~1.6% above last close
    last_close = closes[-1]
    target_vwap = last_close * 1.016
    closes[0] = target_vwap * n - sum(closes[1:])

    volumes = np.full(n, 10_000.0)
    volumes[-1] = 25_000.0  # volume spike

    dates = pd.date_range("2026-04-19 09:30", periods=n, freq="5min")
    return pd.DataFrame({
        "open": closes, "high": closes + 5.0,
        "low": closes - 5.0, "close": closes, "volume": volumes,
    }, index=dates)


def test_long_signal_when_all_conditions_met():
    df = make_mr_df()
    signal = generate(df, symbol="RELIANCE", regime="NORMAL")
    assert signal is not None
    assert signal.side == "LONG"
    assert signal.strategy == "MeanRev"


def test_no_signal_in_high_vol_regime():
    df = make_mr_df()
    assert generate(df, symbol="RELIANCE", regime="HIGH_VOL") is None


def test_no_signal_without_volume_spike():
    df = make_mr_df()
    df["volume"] = 10_000.0  # remove spike
    assert generate(df, symbol="RELIANCE", regime="NORMAL") is None


def test_stop_and_target_levels_correct():
    df = make_mr_df()
    signal = generate(df, symbol="RELIANCE", regime="NORMAL")
    assert signal is not None
    entry = signal.entry_price
    assert abs(signal.stop / entry - 0.995) < 1e-6
    assert abs(signal.target / entry - 1.010) < 1e-6
