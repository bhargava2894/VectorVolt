from __future__ import annotations
import numpy as np
import pandas as pd
from vectorvolt.strategy.ema_crossover import generate


def make_crossover_df(direction: str) -> pd.DataFrame:
    n = 40
    dates = pd.date_range("2026-04-19 09:15", periods=n, freq="5min")
    if direction == "LONG":
        closes = np.concatenate([
            np.linspace(200.0, 190.0, 30),
            np.linspace(190.0, 210.0, 10),
        ])
    else:
        closes = np.concatenate([
            np.linspace(200.0, 210.0, 30),
            np.linspace(210.0, 190.0, 10),
        ])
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
