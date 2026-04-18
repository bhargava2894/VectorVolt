from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from vectorvolt.engine.backtest import run_backtest, BacktestResult, check_intracandle_exit


def make_session_df(n: int = 80) -> pd.DataFrame:
    np.random.seed(0)
    dates = pd.date_range("2026-04-19 09:15", periods=n, freq="5min")
    close = 2000.0 + np.cumsum(np.random.randn(n) * 3)
    open_ = close + np.random.randn(n)
    high = np.maximum(open_, close) + np.abs(np.random.randn(n) * 2)
    low = np.minimum(open_, close) - np.abs(np.random.randn(n) * 2)
    vol = np.random.randint(10_000, 50_000, n).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=dates,
    )


def test_run_backtest_returns_result():
    df = make_session_df(80)
    result = run_backtest(df, symbol="RELIANCE")
    assert isinstance(result, BacktestResult)
    assert 0.0 <= result.win_rate <= 1.0
    assert result.total_trades >= 0


def test_intracandle_exit_sl_only():
    candle = pd.Series({"open": 100.0, "high": 102.0, "low": 98.0, "close": 99.0})
    assert check_intracandle_exit(candle, stop=99.0, target=105.0, side="LONG") == "STOP"


def test_intracandle_exit_tp_only():
    candle = pd.Series({"open": 100.0, "high": 105.0, "low": 99.5, "close": 104.0})
    assert check_intracandle_exit(candle, stop=96.0, target=104.0, side="LONG") == "TARGET"


def test_intracandle_exit_flat_bar(flat_candle):
    result = check_intracandle_exit(flat_candle, stop=99.0, target=101.0, side="LONG")
    # flat_candle: open=high=low=close=100.0 — neither SL nor TP hit
    assert result is None


def test_intracandle_exit_flat_bar_both_hit():
    candle = pd.Series({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0})
    # SL=101 (≥ high=100 for SHORT) and TP=99 (≤ low=100 for SHORT): neither hit
    result = check_intracandle_exit(candle, stop=101.0, target=99.0, side="SHORT")
    assert result is None


def test_intracandle_exit_no_hit():
    candle = pd.Series({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5})
    assert check_intracandle_exit(candle, stop=98.0, target=103.0, side="LONG") is None


def test_intracandle_both_hit_returns_stop_or_target():
    """When both SL and TP are within candle range, result must be STOP or TARGET."""
    candle = pd.Series({"open": 100.0, "high": 105.0, "low": 95.0, "close": 101.0})
    results = set()
    for _ in range(20):
        r = check_intracandle_exit(candle, stop=96.0, target=104.0, side="LONG")
        results.add(r)
    assert results <= {"STOP", "TARGET"}
