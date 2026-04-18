from __future__ import annotations
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """75 synthetic 5-min OHLCV candles for one session (9:15–15:25)."""
    np.random.seed(42)
    n = 75
    dates = pd.date_range("2026-04-19 09:15", periods=n, freq="5min")
    close = 2000.0 + np.cumsum(np.random.randn(n) * 5)
    open_ = close + np.random.randn(n) * 2
    high = np.maximum(open_, close) + np.abs(np.random.randn(n) * 3)
    low = np.minimum(open_, close) - np.abs(np.random.randn(n) * 3)
    volume = np.random.randint(10_000, 100_000, n).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )


@pytest.fixture
def flat_candle() -> pd.Series:
    """A candle where high == low (zero bar_range)."""
    return pd.Series({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 5000.0})
