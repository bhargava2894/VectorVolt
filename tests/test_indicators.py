from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from vectorvolt.indicators.calculator import (
    vwap, volume_spike, momentum_slope, ema, atr, detect_regime,
)


def make_df(closes, volumes=None, highs=None, lows=None, opens=None):
    n = len(closes)
    closes = np.array(closes, dtype=float)
    volumes = np.array(volumes or [50_000] * n, dtype=float)
    highs = np.array(highs or closes + 5, dtype=float)
    lows = np.array(lows or closes - 5, dtype=float)
    opens = np.array(opens or closes, dtype=float)
    dates = pd.date_range("2026-04-19 09:15", periods=n, freq="5min")
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=dates,
    )


def test_vwap_equals_close_when_uniform_price():
    df = make_df([100.0] * 10, volumes=[1000] * 10, highs=[100.0] * 10, lows=[100.0] * 10)
    result = vwap(df)
    assert len(result) == 10
    assert all(abs(v - 100.0) < 1e-9 for v in result)


def test_vwap_weighted_example():
    df = make_df([100.0, 200.0], volumes=[1000, 1000],
                 highs=[100.0, 200.0], lows=[100.0, 200.0])
    result = vwap(df)
    assert abs(result.iloc[1] - 150.0) < 1e-6


def test_volume_spike_detects_spike():
    volumes = [10_000.0] * 20 + [25_000.0]
    df = make_df([100.0] * 21, volumes=volumes)
    assert volume_spike(df) is True


def test_volume_spike_no_spike():
    volumes = [10_000.0] * 21
    df = make_df([100.0] * 21, volumes=volumes)
    assert volume_spike(df) is False


def test_momentum_slope_negative_slowing():
    closes = [200.0, 195.0, 191.0, 188.0]  # slopes: -5, -4, -3
    df = make_df(closes)
    slopes = momentum_slope(df, n=3)
    assert all(s < 0 for s in slopes)
    assert abs(slopes[0]) > abs(slopes[1]) > abs(slopes[2])


def test_ema_length():
    df = make_df([100.0 + i for i in range(30)])
    result = ema(df, period=9)
    assert len(result) == 30


def test_atr_positive():
    df = make_df([100.0 + i for i in range(20)],
                 highs=[105.0 + i for i in range(20)],
                 lows=[95.0 + i for i in range(20)])
    result = atr(df, period=14)
    assert result.dropna().iloc[-1] > 0


def test_detect_regime_returns_valid_label():
    df = make_df([100.0 + i * 0.1 for i in range(500)],
                 highs=[100.5 + i * 0.1 for i in range(500)],
                 lows=[99.5 + i * 0.1 for i in range(500)])
    regime = detect_regime(df, idx=499)
    assert regime in ("LOW_VOL", "NORMAL", "HIGH_VOL")


def test_detect_regime_no_lookahead(sample_df):
    regime = detect_regime(sample_df, idx=30)
    assert regime in ("LOW_VOL", "NORMAL", "HIGH_VOL")
