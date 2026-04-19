from __future__ import annotations
import pandas as pd
import config
from vectorvolt.engine.backtest import run_backtest, BacktestResult


def build_folds(
    df: pd.DataFrame,
    min_train_days: int = config.WALK_FORWARD_MIN_TRAIN_DAYS,
    min_test_days: int = config.WALK_FORWARD_MIN_TEST_DAYS,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Split df into (train, test) pairs using expanding train + fixed test windows.
    Returns empty list if there is not enough data.
    """
    candles_per_day = 78
    min_train_c = min_train_days * candles_per_day
    min_test_c = min_test_days * candles_per_day

    if len(df) < min_train_c + min_test_c:
        return []

    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    test_start = min_train_c
    while test_start + min_test_c <= len(df):
        train = df.iloc[:test_start]
        test = df.iloc[test_start: test_start + min_test_c]
        folds.append((train, test))
        test_start += min_test_c

    return folds


def run_walk_forward(
    df: pd.DataFrame,
    symbol: str,
    capital: float = config.CAPITAL,
) -> list[BacktestResult]:
    """
    Run backtest on each out-of-sample fold. Returns list of test-window results.
    Prints an overfitting warning if any fold's in-sample Sharpe > 1.5x out-of-sample Sharpe.
    """
    folds = build_folds(df)
    if not folds:
        raise ValueError(
            f"Not enough data for walk-forward. Need at least "
            f"{config.WALK_FORWARD_MIN_TRAIN_DAYS + config.WALK_FORWARD_MIN_TEST_DAYS} "
            f"trading days."
        )

    results: list[BacktestResult] = []
    for fold_idx, (train, test) in enumerate(folds, 1):
        in_sample = run_backtest(train, symbol=symbol, capital=capital)
        out_sample = run_backtest(test, symbol=symbol, capital=capital)

        if (in_sample.sharpe_ratio > 0 and
                in_sample.sharpe_ratio > out_sample.sharpe_ratio * 1.5):
            print(
                f"  WARNING fold {fold_idx}: possible overfitting — "
                f"in-sample Sharpe {in_sample.sharpe_ratio:.2f} vs "
                f"out-of-sample {out_sample.sharpe_ratio:.2f}"
            )

        results.append(out_sample)

    return results
