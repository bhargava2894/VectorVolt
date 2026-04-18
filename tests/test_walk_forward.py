from __future__ import annotations
import numpy as np
import pandas as pd
from vectorvolt.engine.walk_forward import run_walk_forward, build_folds


def make_long_df(n_days: int = 200) -> pd.DataFrame:
    np.random.seed(1)
    n = n_days * 78
    dates = pd.date_range("2024-01-02 09:15", periods=n, freq="5min")
    close = 2000.0 + np.cumsum(np.random.randn(n) * 2)
    open_ = close + np.random.randn(n)
    high = np.maximum(open_, close) + np.abs(np.random.randn(n) * 3)
    low = np.minimum(open_, close) - np.abs(np.random.randn(n) * 3)
    vol = np.random.randint(10_000, 80_000, n).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=dates,
    )


def test_build_folds_returns_non_overlapping_test_windows():
    df = make_long_df(200)
    folds = build_folds(df, min_train_days=60, min_test_days=20)
    assert len(folds) >= 1
    test_ranges = [(test.index[0], test.index[-1]) for _, test in folds]
    for i in range(len(test_ranges) - 1):
        assert test_ranges[i][1] < test_ranges[i + 1][0]


def test_build_folds_not_enough_data():
    df = make_long_df(50)
    folds = build_folds(df, min_train_days=60, min_test_days=20)
    assert folds == []


def test_run_walk_forward_returns_list():
    df = make_long_df(200)
    results = run_walk_forward(df, symbol="RELIANCE")
    assert isinstance(results, list)
    assert len(results) >= 1
    for r in results:
        assert hasattr(r, "win_rate")
        assert hasattr(r, "total_trades")
