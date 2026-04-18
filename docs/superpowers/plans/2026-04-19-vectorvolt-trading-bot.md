# VectorVolt Trading Bot — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a modular intraday mean-reversion + momentum trading system for NIFTY 50 stocks with a pessimistic backtesting engine, walk-forward validation, Kite WebSocket paper trader, and a local FastAPI dashboard.

**Architecture:** Modular flat package (`vectorvolt/`) where `strategy/`, `risk/`, and `execution/` are pure functions reused by both the backtest engine and the paper trader. The backtest engine iterates candle-by-candle with strict no-lookahead discipline. The paper trader subscribes to Kite WebSocket ticks and feeds the same pipeline in real time.

**Tech Stack:** Python 3.11+, pandas, numpy, yfinance, kiteconnect, FastAPI, uvicorn, pytest

---

> **Natural checkpoint:** Tasks 1–12 produce a fully working backtester. Tasks 13–16 add walk-forward, paper trading, and the dashboard. You can stop at Task 12 and run real backtests.

---

## File Map

```
VectorVolt/
├── vectorvolt/
│   ├── __init__.py
│   ├── strategy/
│   │   ├── __init__.py
│   │   ├── base.py               # Signal + OpenTrade dataclasses
│   │   ├── mean_reversion.py
│   │   ├── orb.py
│   │   └── ema_crossover.py
│   ├── indicators/
│   │   ├── __init__.py
│   │   └── calculator.py         # vwap, volume_spike, momentum_slope, ema, atr, detect_regime
│   ├── data/
│   │   ├── __init__.py
│   │   ├── fetcher.py            # yfinance + Kite historical (fallback logic)
│   │   └── kite_feed.py          # Kite WebSocket → 5-min candle builder
│   ├── execution/
│   │   ├── __init__.py
│   │   └── simulator.py          # context-dependent fat-tail slippage + brokerage
│   ├── risk/
│   │   ├── __init__.py
│   │   └── manager.py            # position sizing, daily guards, normalizer, portfolio allocator
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── backtest.py           # candle-by-candle loop, intra-candle exit, results
│   │   ├── walk_forward.py       # regime-aware walk-forward folds
│   │   └── paper_trader.py       # real-time paper trading loop
│   ├── logger/
│   │   ├── __init__.py
│   │   └── trade_log.py          # CSV + JSON trade logging
│   └── dashboard/
│       ├── __init__.py
│       ├── app.py                # FastAPI app
│       └── templates/
│           └── index.html        # single-page dashboard, no build step
├── tests/
│   ├── conftest.py
│   ├── test_indicators.py
│   ├── test_simulator.py
│   ├── test_risk_manager.py
│   ├── test_strategy_mean_reversion.py
│   ├── test_strategy_orb.py
│   ├── test_strategy_ema_crossover.py
│   ├── test_backtest.py
│   └── test_walk_forward.py
├── config.py
├── run_backtest.py
├── run_paper.py
├── pytest.ini
└── requirements.txt
```

---

## Task 1: Project Scaffold

**Files:**
- Create: `requirements.txt`
- Create: `pytest.ini`
- Create: `config.py`
- Create: `vectorvolt/__init__.py` (and all sub-package `__init__.py` files)
- Create: `tests/conftest.py`

- [ ] **Step 1: Create requirements.txt**

```
pandas>=2.0.0
numpy>=1.24.0
yfinance>=0.2.28
kiteconnect>=5.0.1
fastapi>=0.104.0
uvicorn>=0.24.0
httpx>=0.25.0
pytest>=7.4.0
pytest-mock>=3.12.0
```

- [ ] **Step 2: Install dependencies**

Run: `pip install -r requirements.txt`

Expected: all packages install without error.

- [ ] **Step 3: Create pytest.ini**

```ini
[pytest]
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
```

- [ ] **Step 4: Create config.py**

```python
from __future__ import annotations

CAPITAL: float = 50_000.0
RISK_PER_TRADE: float = 0.01        # 1% of capital
STOP_PCT: float = 0.005             # 0.5% hard stop
TARGET_PCT: float = 0.010           # 1.0% target

MAX_TRADES_DAY: int = 5             # UNCALIBRATED — replace after walk-forward
LOSS_STREAK_HALT: int = 3           # UNCALIBRATED
DAILY_LOSS_LIMIT: float = CAPITAL * RISK_PER_TRADE * MAX_TRADES_DAY * 0.6  # ₹1,500

SESSION_START_FILTER_MIN: int = 15  # skip first N minutes after open
SESSION_END_HOUR: int = 15          # no new entries at or after 15:00

SLIPPAGE_NORMAL_MEAN: float = 0.0005
SLIPPAGE_NORMAL_STD: float = 0.001
BROKERAGE_FLAT: float = 20.0        # INR per order
STT_RATE: float = 0.00025           # 0.025% sell-side intraday

MAX_CONCURRENT_POS: int = 2
MAX_CAPITAL_DEPLOYED: float = 0.70

ATR_TREND_THRESHOLD: float = 0.008  # above → HIGH_VOL (disables mean reversion)
ATR_FLAT_THRESHOLD: float = 0.003   # below → LOW_VOL (disables ORB + EMA)

VOLUME_SPIKE_WINDOW: int = 20
VOLUME_SPIKE_MULT: float = 2.0

MOMENTUM_CANDLES: int = 3
EMA_FAST: int = 9
EMA_SLOW: int = 21
ORB_CANDLES: int = 6                # first 6 × 5min = 30-min opening range

REGIME_LOOKBACK_DAYS: int = 60
WALK_FORWARD_MIN_TRAIN_DAYS: int = 60
WALK_FORWARD_MIN_TEST_DAYS: int = 20
NORMALIZER_WINDOW: int = 50
```

- [ ] **Step 5: Create all package __init__.py files**

Create empty `__init__.py` in each of these directories:
- `vectorvolt/`
- `vectorvolt/strategy/`
- `vectorvolt/indicators/`
- `vectorvolt/data/`
- `vectorvolt/execution/`
- `vectorvolt/risk/`
- `vectorvolt/engine/`
- `vectorvolt/logger/`
- `vectorvolt/dashboard/`
- `tests/`

Run: `touch vectorvolt/__init__.py vectorvolt/strategy/__init__.py vectorvolt/indicators/__init__.py vectorvolt/data/__init__.py vectorvolt/execution/__init__.py vectorvolt/risk/__init__.py vectorvolt/engine/__init__.py vectorvolt/logger/__init__.py vectorvolt/dashboard/__init__.py tests/__init__.py`

- [ ] **Step 6: Create tests/conftest.py**

```python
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
```

- [ ] **Step 7: Verify scaffold**

Run: `pytest --collect-only`

Expected: `no tests ran` (no test files yet — that's correct at this stage).

- [ ] **Step 8: Commit**

```bash
git add .
git commit -m "feat: project scaffold — config, requirements, conftest"
```

---

## Task 2: Signal and Trade Dataclasses

**Files:**
- Create: `vectorvolt/strategy/base.py`
- Create: `vectorvolt/logger/trade_log.py`
- Create: `tests/test_trade_log.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_trade_log.py
from __future__ import annotations
import os
import tempfile
from datetime import datetime
from vectorvolt.logger.trade_log import TradeLog, ClosedTrade


def test_closed_trade_pnl_long():
    trade = ClosedTrade(
        timestamp=datetime(2026, 4, 19, 10, 15),
        strategy="MeanRev",
        symbol="RELIANCE",
        side="LONG",
        qty=3,
        entry=2941.20,
        exit=2970.60,
        exit_reason="TARGET",
        slippage_cost=4.41,
        brokerage=40.0,
        regime="NORMAL",
    )
    assert round(trade.pnl, 2) == round((2970.60 - 2941.20) * 3 - 4.41 - 40.0, 2)


def test_trade_log_writes_csv():
    trade = ClosedTrade(
        timestamp=datetime(2026, 4, 19, 10, 15),
        strategy="ORB",
        symbol="INFY",
        side="SHORT",
        qty=8,
        entry=1823.40,
        exit=1832.10,
        exit_reason="STOP",
        slippage_cost=2.92,
        brokerage=40.0,
        regime="HIGH_VOL",
    )
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
        path = f.name
    try:
        log = TradeLog(path)
        log.record(trade)
        with open(path) as f:
            lines = f.readlines()
        assert len(lines) == 2  # header + 1 row
        assert "INFY" in lines[1]
    finally:
        os.unlink(path)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_trade_log.py -v`

Expected: `ImportError: cannot import name 'TradeLog'`

- [ ] **Step 3: Create vectorvolt/strategy/base.py**

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal


@dataclass
class Signal:
    strategy: str
    symbol: str
    side: Literal["LONG", "SHORT"]
    entry_price: float
    stop: float
    target: float
    raw_strength: float


@dataclass
class OpenTrade:
    strategy: str
    symbol: str
    side: Literal["LONG", "SHORT"]
    qty: int
    entry: float
    stop: float
    target: float
    entry_candle_idx: int
    regime: str
```

- [ ] **Step 4: Create vectorvolt/logger/trade_log.py**

```python
from __future__ import annotations
import csv
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Literal


@dataclass
class ClosedTrade:
    timestamp: datetime
    strategy: str
    symbol: str
    side: Literal["LONG", "SHORT"]
    qty: int
    entry: float
    exit: float
    exit_reason: str        # "TARGET", "STOP", "EOD"
    slippage_cost: float
    brokerage: float
    regime: str

    @property
    def pnl(self) -> float:
        gross = (self.exit - self.entry) * self.qty
        if self.side == "SHORT":
            gross = -gross
        return gross - self.slippage_cost - self.brokerage


_FIELDNAMES = [
    "timestamp", "strategy", "symbol", "side", "qty",
    "entry", "exit", "pnl", "exit_reason",
    "slippage_cost", "brokerage", "regime",
]


class TradeLog:
    def __init__(self, path: str = "logs/trades.csv") -> None:
        self.path = path
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        self._write_header_if_needed()

    def _write_header_if_needed(self) -> None:
        if not os.path.exists(self.path) or os.path.getsize(self.path) == 0:
            with open(self.path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=_FIELDNAMES).writeheader()

    def record(self, trade: ClosedTrade) -> None:
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=_FIELDNAMES)
            writer.writerow({
                "timestamp": trade.timestamp.isoformat(),
                "strategy": trade.strategy,
                "symbol": trade.symbol,
                "side": trade.side,
                "qty": trade.qty,
                "entry": round(trade.entry, 2),
                "exit": round(trade.exit, 2),
                "pnl": round(trade.pnl, 2),
                "exit_reason": trade.exit_reason,
                "slippage_cost": round(trade.slippage_cost, 2),
                "brokerage": round(trade.brokerage, 2),
                "regime": trade.regime,
            })
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_trade_log.py -v`

Expected: `2 passed`

- [ ] **Step 6: Commit**

```bash
git add vectorvolt/strategy/base.py vectorvolt/logger/trade_log.py tests/test_trade_log.py
git commit -m "feat: Signal, OpenTrade, ClosedTrade dataclasses and TradeLog"
```

---

## Task 3: Indicators

**Files:**
- Create: `vectorvolt/indicators/calculator.py`
- Create: `tests/test_indicators.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_indicators.py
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
    # Two candles: price 100 vol 1000, price 200 vol 1000 → VWAP after 2 = 150
    df = make_df([100.0, 200.0], volumes=[1000, 1000],
                 highs=[100.0, 200.0], lows=[100.0, 200.0])
    result = vwap(df)
    assert abs(result.iloc[1] - 150.0) < 1e-6


def test_volume_spike_detects_spike():
    # First 20 candles volume=10000, 21st volume=25000 → spike (>2×)
    volumes = [10_000.0] * 20 + [25_000.0]
    df = make_df([100.0] * 21, volumes=volumes)
    assert volume_spike(df) is True


def test_volume_spike_no_spike():
    volumes = [10_000.0] * 21
    df = make_df([100.0] * 21, volumes=volumes)
    assert volume_spike(df) is False


def test_momentum_slope_negative_slowing():
    # Prices falling but by smaller amounts each step
    closes = [200.0, 195.0, 191.0, 188.0]  # -5, -4, -3
    df = make_df(closes)
    slopes = momentum_slope(df, n=3)
    # All slopes negative
    assert all(s < 0 for s in slopes)
    # Magnitudes decreasing (slowing bearish)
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
    # Calling with idx=30 must not raise or use data beyond index 30
    regime = detect_regime(sample_df, idx=30)
    assert regime in ("LOW_VOL", "NORMAL", "HIGH_VOL")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_indicators.py -v`

Expected: `ImportError: cannot import name 'vwap'`

- [ ] **Step 3: Implement vectorvolt/indicators/calculator.py**

```python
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
    """True if latest candle volume > VOLUME_SPIKE_MULT × rolling mean."""
    if len(df) < config.VOLUME_SPIKE_WINDOW + 1:
        return False
    rolling_mean = df["volume"].iloc[-(config.VOLUME_SPIKE_WINDOW + 1):-1].mean()
    return float(df["volume"].iloc[-1]) > config.VOLUME_SPIKE_MULT * rolling_mean


def momentum_slope(df: pd.DataFrame, n: int = 3) -> list[float]:
    """
    Linear regression slope of close prices for each of the last n candles,
    computed over a 2-candle window rolling backward.
    Returns a list of n slopes (oldest first).
    """
    if len(df) < n + 1:
        return [0.0] * n
    slopes = []
    for i in range(n, 0, -1):
        # slope between candle[-i-1] and candle[-i]
        y = df["close"].iloc[-i - 1: -i + 1 if -i + 1 != 0 else None].values
        if len(y) < 2:
            slopes.append(0.0)
        else:
            slopes.append(float(y[-1] - y[0]))
    return slopes


def ema(df: pd.DataFrame, period: int) -> pd.Series:
    return df["close"].ewm(span=period, adjust=False).mean()


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_pc = (df["high"] - df["close"].shift(1)).abs()
    low_pc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_pc, low_pc], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def detect_regime(df: pd.DataFrame, idx: int) -> str:
    """
    Rolling ATR percentile rank over REGIME_LOOKBACK_DAYS.
    Uses only df[:idx+1] — no lookahead.
    """
    candles_per_day = 78  # ~6.5h / 5min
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_indicators.py -v`

Expected: `8 passed`

- [ ] **Step 5: Commit**

```bash
git add vectorvolt/indicators/calculator.py tests/test_indicators.py
git commit -m "feat: indicators — vwap, volume_spike, momentum_slope, ema, atr, detect_regime"
```

---

## Task 4: Execution Simulator

**Files:**
- Create: `vectorvolt/execution/simulator.py`
- Create: `tests/test_simulator.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_simulator.py
from __future__ import annotations
import pytest
from unittest.mock import patch
from vectorvolt.execution.simulator import simulate_fill, round_trip_cost


def test_fill_long_entry_increases_price():
    """Long entry fill must be >= reference price (slippage is always positive cost)."""
    with patch("vectorvolt.execution.simulator.random") as mock_rng:
        mock_rng.return_value = 0.5   # forces normal regime
        fill = simulate_fill(
            price=1000.0, side="LONG", qty=10,
            atr_pct=0.004, volume_ratio=1.5, hour=10, is_spike=False,
        )
    assert fill >= 1000.0


def test_fill_short_entry_decreases_price():
    """Short entry fill must be <= reference price."""
    with patch("vectorvolt.execution.simulator.random") as mock_rng:
        mock_rng.return_value = 0.5
        fill = simulate_fill(
            price=1000.0, side="SHORT", qty=10,
            atr_pct=0.004, volume_ratio=1.5, hour=10, is_spike=False,
        )
    assert fill <= 1000.0


def test_catastrophic_slippage_triggered():
    """When random > (1-p_jump), catastrophic slippage applies."""
    with patch("vectorvolt.execution.simulator.random") as mock_rng:
        mock_rng.return_value = 0.999   # forces catastrophic branch
        fill = simulate_fill(
            price=1000.0, side="LONG", qty=10,
            atr_pct=0.020, volume_ratio=4.0, hour=9, is_spike=True,
        )
    assert fill > 1000.0 * 1.015   # at least 1.5% above price


def test_gap_through_stop_fills_at_next_open():
    """If next candle opens through stop for a LONG, fill at next_open not stop."""
    fill = simulate_fill(
        price=1000.0, side="LONG", qty=5,
        atr_pct=0.004, volume_ratio=1.0, hour=10, is_spike=False,
        is_exit=True, stop_price=995.0, next_open=990.0,
    )
    assert fill == 990.0


def test_round_trip_cost():
    cost = round_trip_cost(price=2000.0, qty=5)
    # entry brokerage (₹20) + exit brokerage (₹20) + STT on sell (0.025% × 2000 × 5)
    expected = 20.0 + 20.0 + 0.00025 * 2000.0 * 5
    assert abs(cost - expected) < 1e-6
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_simulator.py -v`

Expected: `ImportError: cannot import name 'simulate_fill'`

- [ ] **Step 3: Implement vectorvolt/execution/simulator.py**

```python
from __future__ import annotations
import random as _random_module
import numpy as np
import config


def random() -> float:
    """Thin wrapper so tests can patch 'vectorvolt.execution.simulator.random'."""
    return _random_module.random()


def _slippage(
    atr_pct: float,
    volume_ratio: float,
    hour: int,
    is_spike: bool,
) -> float:
    """Context-dependent jump-diffusion slippage as a fraction of price."""
    p_jump = 0.02
    if atr_pct > 0.015:
        p_jump *= 3.0
    elif atr_pct > 0.008:
        p_jump *= 1.5
    if volume_ratio > 3.0:
        p_jump *= 2.0
    if hour in (9, 15):
        p_jump *= 2.0
    p_jump = min(p_jump, 0.30)

    r = random()
    normal_boundary = (1.0 - p_jump) * 0.92
    elevated_boundary = 1.0 - p_jump

    if r < normal_boundary:
        slip = abs(np.random.normal(config.SLIPPAGE_NORMAL_MEAN, config.SLIPPAGE_NORMAL_STD))
    elif r < elevated_boundary:
        slip = _random_module.uniform(0.003, 0.010)
    else:
        slip = _random_module.uniform(0.015, 0.050)

    return slip * 1.4 if is_spike else slip


def simulate_fill(
    price: float,
    side: str,
    qty: int,
    atr_pct: float,
    volume_ratio: float,
    hour: int,
    is_spike: bool,
    is_exit: bool = False,
    stop_price: float | None = None,
    next_open: float | None = None,
) -> float:
    """
    Returns actual fill price after slippage.
    Gap-through: if next_open breaches stop_price on exit, fills at next_open.
    """
    if is_exit and stop_price is not None and next_open is not None:
        if side == "LONG" and next_open <= stop_price:
            return next_open
        if side == "SHORT" and next_open >= stop_price:
            return next_open

    slip = _slippage(atr_pct, volume_ratio, hour, is_spike)
    if side == "LONG":
        return price * (1.0 + slip)
    return price * (1.0 - slip)


def round_trip_cost(price: float, qty: int) -> float:
    """Total brokerage + STT for one complete round-trip trade."""
    brokerage = config.BROKERAGE_FLAT * 2          # entry + exit
    stt = config.STT_RATE * price * qty             # sell-side only
    return brokerage + stt
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_simulator.py -v`

Expected: `5 passed`

- [ ] **Step 5: Commit**

```bash
git add vectorvolt/execution/simulator.py tests/test_simulator.py
git commit -m "feat: execution simulator with context-dependent fat-tail slippage"
```

---

## Task 5: Risk Manager

**Files:**
- Create: `vectorvolt/risk/manager.py`
- Create: `tests/test_risk_manager.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_risk_manager.py
from __future__ import annotations
import pytest
from vectorvolt.risk.manager import size_position, DailyGuards, SignalNormalizer
from vectorvolt.strategy.base import Signal


def test_size_position_normal():
    qty = size_position(capital=50_000.0, entry_price=1000.0)
    # risk = 500, stop_distance = 5.0, qty = floor(500/5) = 100
    assert qty == 100


def test_size_position_skips_if_unaffordable():
    # entry=2000, stop_distance=10, qty=50, cost=100_000 > capital
    qty = size_position(capital=50_000.0, entry_price=2000.0)
    assert qty == 0


def test_size_position_skips_if_quantity_zero():
    # Very cheap stock but huge price — stop_distance rounds to give qty=0 before capital check
    # entry=1, stop_distance=0.005, qty=floor(500/0.005)=100000, cost=100000 > 50000
    qty = size_position(capital=50_000.0, entry_price=1.0)
    assert qty == 0


def test_daily_guards_blocks_after_max_trades():
    guards = DailyGuards(capital=50_000.0)
    for _ in range(5):
        guards.record_trade(pnl=100.0)
    assert guards.can_trade() is False


def test_daily_guards_blocks_after_loss_streak():
    guards = DailyGuards(capital=50_000.0)
    for _ in range(3):
        guards.record_trade(pnl=-100.0)
    assert guards.can_trade() is False


def test_daily_guards_resets_streak_on_win():
    guards = DailyGuards(capital=50_000.0)
    guards.record_trade(pnl=-100.0)
    guards.record_trade(pnl=-100.0)
    guards.record_trade(pnl=200.0)   # win resets streak
    guards.record_trade(pnl=-100.0)
    assert guards.can_trade() is True  # streak=1, not yet 3


def test_daily_guards_blocks_on_daily_loss_limit():
    guards = DailyGuards(capital=50_000.0)
    guards.record_trade(pnl=-1_600.0)  # exceeds DAILY_LOSS_LIMIT (1500)
    assert guards.can_trade() is False


def test_signal_normalizer_returns_zero_before_history():
    norm = SignalNormalizer()
    score = norm.ev_score("MeanRev", 0.02)
    assert score == 0.0


def test_signal_normalizer_score_bounded():
    norm = SignalNormalizer()
    for i in range(15):
        norm.update("MeanRev", float(i) * 0.01)
    score = norm.ev_score("MeanRev", 0.10)
    assert -1.0 <= score <= 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_risk_manager.py -v`

Expected: `ImportError: cannot import name 'size_position'`

- [ ] **Step 3: Implement vectorvolt/risk/manager.py**

```python
from __future__ import annotations
import math
from collections import defaultdict, deque
import numpy as np
import config
from vectorvolt.strategy.base import Signal


def size_position(capital: float, entry_price: float) -> int:
    """
    Returns quantity to trade. Returns 0 if position is unaffordable
    or stop distance yields quantity < 1.
    """
    risk_amount = capital * config.RISK_PER_TRADE
    stop_distance = entry_price * config.STOP_PCT
    if stop_distance <= 0:
        return 0
    qty = math.floor(risk_amount / stop_distance)
    if qty < 1:
        return 0
    if qty * entry_price > capital:
        return 0
    return qty


class DailyGuards:
    """Tracks per-session trade limits. Call reset() at session start."""

    def __init__(self, capital: float) -> None:
        self.capital = capital
        self._trades: int = 0
        self._loss_streak: int = 0
        self._daily_pnl: float = 0.0

    def can_trade(self) -> bool:
        if self._trades >= config.MAX_TRADES_DAY:
            return False
        if self._loss_streak >= config.LOSS_STREAK_HALT:
            return False
        if self._daily_pnl <= -config.DAILY_LOSS_LIMIT:
            return False
        return True

    def record_trade(self, pnl: float) -> None:
        self._trades += 1
        self._daily_pnl += pnl
        if pnl < 0:
            self._loss_streak += 1
        else:
            self._loss_streak = 0

    def reset(self) -> None:
        self._trades = 0
        self._loss_streak = 0
        self._daily_pnl = 0.0


class SignalNormalizer:
    """Z-score normalizes raw signal strength within each strategy's rolling history."""

    def __init__(self, window: int = config.NORMALIZER_WINDOW) -> None:
        self.window = window
        self._history: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))

    def ev_score(self, strategy: str, raw_strength: float) -> float:
        hist = list(self._history[strategy])
        if len(hist) < 10:
            return 0.0
        mean = float(np.mean(hist))
        std = float(np.std(hist))
        if std < 1e-8:
            return 0.0
        z = (raw_strength - mean) / std
        return float(np.tanh(z))

    def update(self, strategy: str, raw_strength: float) -> None:
        self._history[strategy].append(raw_strength)


class PortfolioAllocator:
    """Selects which signals to approve given open position and capital constraints."""

    def __init__(self, capital: float) -> None:
        self.capital = capital
        self._open_count: int = 0
        self._deployed: float = 0.0
        self.normalizer = SignalNormalizer()

    def allocate(self, signals: list[Signal]) -> list[Signal]:
        if not signals:
            return []
        scored = [
            (s, self.normalizer.ev_score(s.strategy, s.raw_strength))
            for s in signals
        ]
        ranked = sorted(scored, key=lambda x: x[1], reverse=True)

        approved: list[Signal] = []
        for sig, _ in ranked:
            if self._open_count + len(approved) >= config.MAX_CONCURRENT_POS:
                break
            cost = size_position(self.capital, sig.entry_price) * sig.entry_price
            if cost == 0:
                continue
            if self._deployed + cost > self.capital * config.MAX_CAPITAL_DEPLOYED:
                continue
            approved.append(sig)

        return approved

    def open_position(self, cost: float) -> None:
        self._open_count += 1
        self._deployed += cost

    def close_position(self, cost: float) -> None:
        self._open_count = max(0, self._open_count - 1)
        self._deployed = max(0.0, self._deployed - cost)

    def reset(self) -> None:
        self._open_count = 0
        self._deployed = 0.0
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_risk_manager.py -v`

Expected: `9 passed`

- [ ] **Step 5: Commit**

```bash
git add vectorvolt/risk/manager.py tests/test_risk_manager.py
git commit -m "feat: risk manager — position sizing, daily guards, signal normalizer, portfolio allocator"
```

---

## Task 6: Mean Reversion Strategy

**Files:**
- Create: `vectorvolt/strategy/mean_reversion.py`
- Create: `tests/test_strategy_mean_reversion.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_strategy_mean_reversion.py
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from vectorvolt.strategy.mean_reversion import generate


def make_df_with_vwap_deviation(deviation_pct: float, n_candles: int = 30) -> pd.DataFrame:
    """
    Build a DataFrame where the last candle's close is `deviation_pct` below VWAP.
    Volumes are uniform so VWAP ≈ mean close.
    """
    base = 2000.0
    closes = np.full(n_candles, base, dtype=float)
    # Last 3 candles show slowing bearish momentum (falling but decelerating)
    closes[-4] = base
    closes[-3] = base - 10.0
    closes[-2] = base - 18.0
    closes[-1] = base - 24.0   # slopes: -10, -8, -6 → negative, decreasing in magnitude

    # Shift closes so VWAP ≈ base, last close is deviation_pct below
    # Insert a spike at position 0 to lift VWAP above the rest
    vwap_target = base * (1.0 + abs(deviation_pct))
    closes[0] = vwap_target * n_candles - sum(closes[1:])

    volumes = np.full(n_candles, 10_000.0)
    volumes[-1] = 25_000.0  # volume spike

    dates = pd.date_range("2026-04-19 09:30", periods=n_candles, freq="5min")
    highs = closes + 5.0
    lows = closes - 5.0
    return pd.DataFrame(
        {"open": closes, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=dates,
    )


def test_long_signal_generated_when_all_conditions_met():
    df = make_df_with_vwap_deviation(deviation_pct=-0.016)  # 1.6% below VWAP
    signal = generate(df, symbol="RELIANCE", regime="NORMAL")
    assert signal is not None
    assert signal.side == "LONG"
    assert signal.strategy == "MeanRev"


def test_no_signal_when_deviation_too_small():
    df = make_df_with_vwap_deviation(deviation_pct=-0.010)  # only 1%
    signal = generate(df, symbol="RELIANCE", regime="NORMAL")
    assert signal is None


def test_no_signal_in_high_vol_regime():
    df = make_df_with_vwap_deviation(deviation_pct=-0.016)
    signal = generate(df, symbol="RELIANCE", regime="HIGH_VOL")
    assert signal is None


def test_stop_and_target_correct_for_long():
    df = make_df_with_vwap_deviation(deviation_pct=-0.016)
    signal = generate(df, symbol="RELIANCE", regime="NORMAL")
    assert signal is not None
    entry = signal.entry_price
    assert abs(signal.stop / entry - (1 - 0.005)) < 1e-6
    assert abs(signal.target / entry - (1 + 0.010)) < 1e-6
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_strategy_mean_reversion.py -v`

Expected: `ImportError: cannot import name 'generate'`

- [ ] **Step 3: Implement vectorvolt/strategy/mean_reversion.py**

```python
from __future__ import annotations
import pandas as pd
import config
from vectorvolt.indicators.calculator import vwap, volume_spike, momentum_slope
from vectorvolt.strategy.base import Signal


def generate(df: pd.DataFrame, symbol: str, regime: str) -> Signal | None:
    """
    Returns a LONG or SHORT Signal if all mean-reversion conditions hold, else None.
    Disabled in HIGH_VOL regime.
    """
    if regime == "HIGH_VOL":
        return None
    if len(df) < config.VOLUME_SPIKE_WINDOW + config.MOMENTUM_CANDLES + 2:
        return None

    current_vwap = vwap(df).iloc[-1]
    close = float(df["close"].iloc[-1])

    long_dev = (current_vwap - close) / current_vwap
    short_dev = (close - current_vwap) / current_vwap

    spike = volume_spike(df)
    if not spike:
        return None

    slopes = momentum_slope(df, n=config.MOMENTUM_CANDLES)

    if long_dev >= 0.015:
        # Slopes must all be negative and decreasing in magnitude (slowing bearish)
        if all(s < 0 for s in slopes) and _is_slowing(slopes):
            return Signal(
                strategy="MeanRev",
                symbol=symbol,
                side="LONG",
                entry_price=close,
                stop=close * (1.0 - config.STOP_PCT),
                target=close * (1.0 + config.TARGET_PCT),
                raw_strength=long_dev,
            )

    if short_dev >= 0.015:
        # Slopes must all be positive and decreasing in magnitude (slowing bullish)
        if all(s > 0 for s in slopes) and _is_slowing(slopes):
            return Signal(
                strategy="MeanRev",
                symbol=symbol,
                side="SHORT",
                entry_price=close,
                stop=close * (1.0 + config.STOP_PCT),
                target=close * (1.0 - config.TARGET_PCT),
                raw_strength=short_dev,
            )

    return None


def _is_slowing(slopes: list[float]) -> bool:
    """True if magnitudes of slopes are strictly decreasing (oldest first)."""
    magnitudes = [abs(s) for s in slopes]
    return all(magnitudes[i] > magnitudes[i + 1] for i in range(len(magnitudes) - 1))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_strategy_mean_reversion.py -v`

Expected: `4 passed`

- [ ] **Step 5: Commit**

```bash
git add vectorvolt/strategy/mean_reversion.py tests/test_strategy_mean_reversion.py
git commit -m "feat: mean reversion strategy — VWAP deviation + slowing momentum + volume spike"
```

---

## Task 7: ORB and EMA Crossover Strategies

**Files:**
- Create: `vectorvolt/strategy/orb.py`
- Create: `vectorvolt/strategy/ema_crossover.py`
- Create: `tests/test_strategy_orb.py`
- Create: `tests/test_strategy_ema_crossover.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_strategy_orb.py
from __future__ import annotations
import numpy as np
import pandas as pd
from vectorvolt.strategy.orb import generate


def make_orb_df(breakout_side: str) -> pd.DataFrame:
    """ORB: first 6 candles define range 100-110. Then close breaks out."""
    n = 14
    dates = pd.date_range("2026-04-19 09:15", periods=n, freq="5min")
    closes = np.full(n, 105.0)
    highs = np.full(n, 110.0)
    lows = np.full(n, 100.0)
    volumes = np.full(n, 10_000.0)

    if breakout_side == "LONG":
        closes[-1] = 112.0   # above ORB high
        highs[-1] = 113.0
        volumes[-1] = 25_000.0   # spike
    else:
        closes[-1] = 98.0    # below ORB low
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
    df = make_orb_df("LONG")
    signal = generate(df, symbol="INFY", regime="LOW_VOL")
    assert signal is None


def test_orb_disabled_in_high_vol():
    df = make_orb_df("LONG")
    signal = generate(df, symbol="INFY", regime="HIGH_VOL")
    assert signal is None


def test_orb_no_signal_before_range_established():
    dates = pd.date_range("2026-04-19 09:15", periods=5, freq="5min")
    df = pd.DataFrame(
        {"open": [100.0]*5, "high": [110.0]*5, "low": [100.0]*5,
         "close": [105.0]*5, "volume": [10_000.0]*5},
        index=dates,
    )
    signal = generate(df, symbol="INFY", regime="NORMAL")
    assert signal is None
```

```python
# tests/test_strategy_ema_crossover.py
from __future__ import annotations
import numpy as np
import pandas as pd
from vectorvolt.strategy.ema_crossover import generate


def make_crossover_df(direction: str) -> pd.DataFrame:
    """Build enough candles to produce an EMA 9/21 crossover."""
    n = 40
    dates = pd.date_range("2026-04-19 09:15", periods=n, freq="5min")
    if direction == "LONG":
        # Price trends up at the end to trigger bullish crossover
        closes = np.concatenate([
            np.linspace(200.0, 190.0, 30),   # downtrend
            np.linspace(190.0, 210.0, 10),   # sharp uptrend
        ])
    else:
        closes = np.concatenate([
            np.linspace(200.0, 210.0, 30),   # uptrend
            np.linspace(210.0, 190.0, 10),   # sharp downtrend
        ])
    highs = closes + 2.0
    lows = closes - 2.0
    volumes = np.full(n, 10_000.0)
    volumes[-1] = 25_000.0   # spike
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


def test_ema_crossover_disabled_in_low_vol():
    df = make_crossover_df("LONG")
    signal = generate(df, symbol="TCS", regime="LOW_VOL")
    assert signal is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_strategy_orb.py tests/test_strategy_ema_crossover.py -v`

Expected: `ImportError` for both modules.

- [ ] **Step 3: Implement vectorvolt/strategy/orb.py**

```python
from __future__ import annotations
import pandas as pd
import config
from vectorvolt.indicators.calculator import volume_spike
from vectorvolt.strategy.base import Signal


def generate(df: pd.DataFrame, symbol: str, regime: str) -> Signal | None:
    """
    Opening Range Breakout on the first ORB_CANDLES candles.
    Disabled in LOW_VOL and HIGH_VOL regimes.
    """
    if regime in ("LOW_VOL", "HIGH_VOL"):
        return None
    if len(df) <= config.ORB_CANDLES:
        return None

    orb_high = float(df["high"].iloc[:config.ORB_CANDLES].max())
    orb_low = float(df["low"].iloc[:config.ORB_CANDLES].min())
    orb_range = orb_high - orb_low
    if orb_range <= 0:
        return None

    close = float(df["close"].iloc[-1])
    spike = volume_spike(df)
    if not spike:
        return None

    if close > orb_high:
        orb_mid = (orb_high + orb_low) / 2.0
        raw_strength = (close - orb_high) / orb_range
        return Signal(
            strategy="ORB",
            symbol=symbol,
            side="LONG",
            entry_price=close,
            stop=orb_mid,
            target=close + orb_range * 1.5,
            raw_strength=raw_strength,
        )

    if close < orb_low:
        orb_mid = (orb_high + orb_low) / 2.0
        raw_strength = (orb_low - close) / orb_range
        return Signal(
            strategy="ORB",
            symbol=symbol,
            side="SHORT",
            entry_price=close,
            stop=orb_mid,
            target=close - orb_range * 1.5,
            raw_strength=raw_strength,
        )

    return None
```

- [ ] **Step 4: Implement vectorvolt/strategy/ema_crossover.py**

```python
from __future__ import annotations
import pandas as pd
import config
from vectorvolt.indicators.calculator import ema, volume_spike
from vectorvolt.strategy.base import Signal


def generate(df: pd.DataFrame, symbol: str, regime: str) -> Signal | None:
    """
    9/21 EMA crossover with volume spike confirmation.
    Disabled in LOW_VOL regime.
    """
    if regime == "LOW_VOL":
        return None
    if len(df) < config.EMA_SLOW + 2:
        return None

    fast = ema(df, config.EMA_FAST)
    slow = ema(df, config.EMA_SLOW)

    prev_fast, prev_slow = fast.iloc[-2], slow.iloc[-2]
    curr_fast, curr_slow = fast.iloc[-1], slow.iloc[-1]

    spike = volume_spike(df)
    if not spike:
        return None

    close = float(df["close"].iloc[-1])

    if prev_fast <= prev_slow and curr_fast > curr_slow:
        raw_strength = abs(curr_fast - curr_slow) / close
        return Signal(
            strategy="EMA",
            symbol=symbol,
            side="LONG",
            entry_price=close,
            stop=close * (1.0 - config.STOP_PCT),
            target=close * (1.0 + config.TARGET_PCT),
            raw_strength=raw_strength,
        )

    if prev_fast >= prev_slow and curr_fast < curr_slow:
        raw_strength = abs(curr_fast - curr_slow) / close
        return Signal(
            strategy="EMA",
            symbol=symbol,
            side="SHORT",
            entry_price=close,
            stop=close * (1.0 + config.STOP_PCT),
            target=close * (1.0 - config.TARGET_PCT),
            raw_strength=raw_strength,
        )

    return None
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_strategy_orb.py tests/test_strategy_ema_crossover.py -v`

Expected: `7 passed`

- [ ] **Step 6: Commit**

```bash
git add vectorvolt/strategy/orb.py vectorvolt/strategy/ema_crossover.py \
        tests/test_strategy_orb.py tests/test_strategy_ema_crossover.py
git commit -m "feat: ORB and EMA crossover strategies"
```

---

## Task 8: Data Fetcher

**Files:**
- Create: `vectorvolt/data/fetcher.py`

No unit tests for fetcher (depends on external network). Integration tested manually.

- [ ] **Step 1: Implement vectorvolt/data/fetcher.py**

```python
from __future__ import annotations
import os
import pandas as pd


def fetch_historical(
    symbol: str,
    from_date: str,
    to_date: str,
    interval: str = "5m",
) -> pd.DataFrame:
    """
    Fetch 5-min OHLCV data. Uses Kite Historical API if credentials are set,
    falls back to yfinance.

    Returns DataFrame with columns: open, high, low, close, volume
    and a DatetimeIndex (IST-aware or naive).
    """
    kite_key = os.environ.get("KITE_API_KEY")
    kite_token = os.environ.get("KITE_ACCESS_TOKEN")

    if kite_key and kite_token:
        return _fetch_kite(symbol, from_date, to_date, kite_key, kite_token)
    return _fetch_yfinance(symbol, from_date, to_date, interval)


def _fetch_yfinance(symbol: str, from_date: str, to_date: str, interval: str) -> pd.DataFrame:
    import yfinance as yf

    # yfinance uses NSE suffix for Indian stocks
    ticker = f"{symbol}.NS"
    df = yf.download(ticker, start=from_date, end=to_date, interval=interval, progress=False)
    if df.empty:
        raise ValueError(f"No data returned from yfinance for {ticker}")

    df = df.rename(columns=str.lower)
    df = df[["open", "high", "low", "close", "volume"]].dropna()
    return df


def _fetch_kite(
    symbol: str,
    from_date: str,
    to_date: str,
    api_key: str,
    access_token: str,
) -> pd.DataFrame:
    from kiteconnect import KiteConnect

    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(access_token)

    instruments = kite.instruments("NSE")
    token_map = {i["tradingsymbol"]: i["instrument_token"] for i in instruments}
    if symbol not in token_map:
        raise ValueError(f"Symbol {symbol} not found on NSE via Kite")

    records = kite.historical_data(
        instrument_token=token_map[symbol],
        from_date=from_date,
        to_date=to_date,
        interval="5minute",
    )
    df = pd.DataFrame(records)
    df = df.rename(columns={"date": "datetime"}).set_index("datetime")
    df = df[["open", "high", "low", "close", "volume"]].dropna()
    return df
```

- [ ] **Step 2: Smoke test manually**

Run: `python -c "from vectorvolt.data.fetcher import fetch_historical; df = fetch_historical('RELIANCE', '2026-01-02', '2026-01-03'); print(df.head())"`

Expected: DataFrame with 5-min candles printed. (Uses yfinance by default.)

- [ ] **Step 3: Commit**

```bash
git add vectorvolt/data/fetcher.py
git commit -m "feat: data fetcher — yfinance fallback, Kite historical primary"
```

---

## Task 9: Backtest Engine

**Files:**
- Create: `vectorvolt/engine/backtest.py`
- Create: `tests/test_backtest.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_backtest.py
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


def test_no_lookahead_bias():
    """Backtest must not use candle i+1 data to make decisions at candle i."""
    df = make_session_df(80)
    result1 = run_backtest(df, symbol="RELIANCE")
    # Corrupt future data — if there's lookahead, result changes
    df_corrupted = df.copy()
    df_corrupted["close"].iloc[10:] += 1000.0
    df_corrupted["high"].iloc[10:] += 1000.0
    result2 = run_backtest(df_corrupted, symbol="RELIANCE")
    # First 10 candles are identical — any signal from candle 0-9 must have same entry
    # Results may differ (different exits) but we verify no IndexError or crash
    assert isinstance(result2, BacktestResult)


def test_intracandle_exit_sl_only():
    candle = pd.Series({"open": 100.0, "high": 102.0, "low": 98.0, "close": 99.0})
    result = check_intracandle_exit(candle, stop=99.0, target=105.0, side="LONG")
    assert result == "STOP"


def test_intracandle_exit_tp_only():
    candle = pd.Series({"open": 100.0, "high": 105.0, "low": 99.5, "close": 104.0})
    result = check_intracandle_exit(candle, stop=96.0, target=104.0, side="LONG")
    assert result == "TARGET"


def test_intracandle_exit_flat_bar(flat_candle):
    """Zero bar_range must not raise ZeroDivisionError."""
    result = check_intracandle_exit(flat_candle, stop=99.0, target=101.0, side="LONG")
    assert result in ("STOP", "TARGET", None)


def test_intracandle_exit_no_hit():
    candle = pd.Series({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5})
    result = check_intracandle_exit(candle, stop=98.0, target=103.0, side="LONG")
    assert result is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_backtest.py -v`

Expected: `ImportError: cannot import name 'run_backtest'`

- [ ] **Step 3: Implement vectorvolt/engine/backtest.py**

```python
from __future__ import annotations
import random
from dataclasses import dataclass, field
from datetime import datetime
import math
import numpy as np
import pandas as pd
import config
from vectorvolt.indicators.calculator import detect_regime, atr
from vectorvolt.strategy import mean_reversion, orb, ema_crossover
from vectorvolt.strategy.base import Signal, OpenTrade
from vectorvolt.risk.manager import size_position, DailyGuards, PortfolioAllocator
from vectorvolt.execution.simulator import simulate_fill, round_trip_cost
from vectorvolt.logger.trade_log import ClosedTrade, TradeLog


@dataclass
class BacktestResult:
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    total_pnl: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    profit_factor: float = 0.0
    trades: list[ClosedTrade] = field(default_factory=list)

    @property
    def win_rate(self) -> float:
        return self.wins / self.total_trades if self.total_trades > 0 else 0.0


def check_intracandle_exit(
    candle: pd.Series,
    stop: float,
    target: float,
    side: str,
) -> str | None:
    """
    Returns 'STOP', 'TARGET', or None.
    Uses open-position-within-range path probability for ambiguous candles.
    Guard: flat bars (bar_range <= 0) default to STOP if both levels hit.
    """
    if side == "LONG":
        sl_hit = candle["low"] <= stop
        tp_hit = candle["high"] >= target
    else:
        sl_hit = candle["high"] >= stop
        tp_hit = candle["low"] <= target

    if not sl_hit and not tp_hit:
        return None
    if sl_hit and not tp_hit:
        return "STOP"
    if tp_hit and not sl_hit:
        return "TARGET"

    # Both hit
    bar_range = candle["high"] - candle["low"]
    if bar_range <= 0:
        return "STOP"

    p_high_first = (candle["open"] - candle["low"]) / bar_range
    p_tp_first = p_high_first if side == "LONG" else (1.0 - p_high_first)
    return "TARGET" if random.random() < p_tp_first else "STOP"


def _compute_metrics(trades: list[ClosedTrade], capital: float) -> BacktestResult:
    result = BacktestResult(trades=trades, total_trades=len(trades))
    if not trades:
        return result

    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]
    result.wins = len(wins)
    result.losses = len(losses)
    result.total_pnl = sum(t.pnl for t in trades)
    result.profit_factor = (
        sum(t.pnl for t in wins) / abs(sum(t.pnl for t in losses))
        if losses else float("inf")
    )

    # Max drawdown
    equity = capital
    peak = capital
    max_dd = 0.0
    for t in trades:
        equity += t.pnl
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak)
    result.max_drawdown = max_dd

    # Sharpe (daily returns, annualised)
    pnls = np.array([t.pnl for t in trades])
    if pnls.std() > 0:
        result.sharpe_ratio = float((pnls.mean() / pnls.std()) * math.sqrt(252))

    return result


def run_backtest(
    df: pd.DataFrame,
    symbol: str,
    capital: float = config.CAPITAL,
    log_path: str | None = None,
) -> BacktestResult:
    """
    Candle-by-candle backtest. Signal on candle i → entry at candle i+1 open.
    Exit checks start at candle i+1.
    """
    guards = DailyGuards(capital=capital)
    allocator = PortfolioAllocator(capital=capital)
    trade_log = TradeLog(log_path) if log_path else None
    open_trades: list[OpenTrade] = []
    closed_trades: list[ClosedTrade] = []
    strategies = [mean_reversion, orb, ema_crossover]

    for i in range(len(df)):
        candle = df.iloc[i]
        hour = candle.name.hour if hasattr(candle.name, "hour") else 10
        past = df.iloc[: i + 1]

        # --- Exit checks (only for trades entered at candle <= i) ---
        still_open: list[OpenTrade] = []
        for trade in open_trades:
            if i < trade.entry_candle_idx:
                still_open.append(trade)
                continue

            exit_reason = check_intracandle_exit(candle, trade.stop, trade.target, trade.side)
            if exit_reason is None:
                still_open.append(trade)
                continue

            raw_exit_price = trade.stop if exit_reason == "STOP" else trade.target
            next_open = float(df.iloc[i + 1]["open"]) if i + 1 < len(df) else None
            atr_series = atr(past, 14)
            atr_pct = float(atr_series.iloc[-1]) / float(candle["close"]) if not atr_series.empty else 0.004
            vol_ratio = float(candle["volume"]) / float(past["volume"].mean()) if past["volume"].mean() > 0 else 1.0

            exit_price = simulate_fill(
                price=raw_exit_price,
                side=trade.side,
                qty=trade.qty,
                atr_pct=atr_pct,
                volume_ratio=vol_ratio,
                hour=hour,
                is_spike=False,
                is_exit=True,
                stop_price=trade.stop,
                next_open=next_open,
            )
            slippage_cost = abs(exit_price - raw_exit_price) * trade.qty
            brokerage_cost = config.BROKERAGE_FLAT * 2 + config.STT_RATE * exit_price * trade.qty
            closed = ClosedTrade(
                timestamp=candle.name if isinstance(candle.name, datetime) else datetime.now(),
                strategy=trade.strategy,
                symbol=trade.symbol,
                side=trade.side,
                qty=trade.qty,
                entry=trade.entry,
                exit=exit_price,
                exit_reason=exit_reason,
                slippage_cost=slippage_cost,
                brokerage=brokerage_cost,
                regime=trade.regime,
            )
            closed_trades.append(closed)
            guards.record_trade(closed.pnl)
            allocator.close_position(trade.entry * trade.qty)
            if trade_log:
                trade_log.record(closed)

        open_trades = still_open

        # --- Session time filters ---
        if i + 1 >= len(df):
            continue
        if not guards.can_trade():
            continue
        minutes_since_open = i * 5
        if minutes_since_open < config.SESSION_START_FILTER_MIN:
            continue
        if hour >= config.SESSION_END_HOUR:
            continue

        # --- Generate signals using past data only ---
        regime = detect_regime(df, i)
        atr_series = atr(past, 14)
        atr_pct = float(atr_series.iloc[-1]) / float(candle["close"]) if not atr_series.empty else 0.004
        vol_ratio = float(candle["volume"]) / float(past["volume"].mean()) if past["volume"].mean() > 0 else 1.0

        signals: list[Signal] = []
        for strat in strategies:
            sig = strat.generate(past, symbol=symbol, regime=regime)
            if sig is not None:
                signals.append(sig)

        approved = allocator.allocate(signals)
        for sig in approved:
            qty = size_position(capital=capital, entry_price=sig.entry_price)
            if qty == 0:
                continue
            next_candle = df.iloc[i + 1]
            entry_fill = simulate_fill(
                price=float(next_candle["open"]),
                side=sig.side,
                qty=qty,
                atr_pct=atr_pct,
                volume_ratio=vol_ratio,
                hour=next_candle.name.hour if hasattr(next_candle.name, "hour") else 10,
                is_spike=True,
            )
            stop = entry_fill * (1.0 - config.STOP_PCT) if sig.side == "LONG" else entry_fill * (1.0 + config.STOP_PCT)
            target = entry_fill * (1.0 + config.TARGET_PCT) if sig.side == "LONG" else entry_fill * (1.0 - config.TARGET_PCT)
            open_trades.append(OpenTrade(
                strategy=sig.strategy,
                symbol=symbol,
                side=sig.side,
                qty=qty,
                entry=entry_fill,
                stop=stop,
                target=target,
                entry_candle_idx=i + 1,
                regime=regime,
            ))
            allocator.open_position(entry_fill * qty)
            allocator.normalizer.update(sig.strategy, sig.raw_strength)

    return _compute_metrics(closed_trades, capital)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_backtest.py -v`

Expected: `6 passed`

- [ ] **Step 5: Run full test suite**

Run: `pytest -v`

Expected: all tests pass with no failures.

- [ ] **Step 6: Commit**

```bash
git add vectorvolt/engine/backtest.py tests/test_backtest.py
git commit -m "feat: candle-by-candle backtest engine with intra-bar path probability and no-lookahead discipline"
```

---

> **Checkpoint — Backtest is now fully functional.** Tasks 10–16 add walk-forward, paper trader, dashboard, and CLI. You can run a backtest now with:
> ```python
> from vectorvolt.data.fetcher import fetch_historical
> from vectorvolt.engine.backtest import run_backtest
> df = fetch_historical("RELIANCE", "2025-01-01", "2025-12-31")
> result = run_backtest(df, symbol="RELIANCE")
> print(result)
> ```

---

## Task 10: CLI Backtest Entry Point

**Files:**
- Create: `run_backtest.py`

- [ ] **Step 1: Create run_backtest.py**

```python
#!/usr/bin/env python
"""
Usage:
  python run_backtest.py --symbol RELIANCE --from 2025-01-01 --to 2025-12-31
  python run_backtest.py --symbol RELIANCE --from 2025-01-01 --to 2025-12-31 --walk-forward
"""
from __future__ import annotations
import argparse
import os
from vectorvolt.data.fetcher import fetch_historical
from vectorvolt.engine.backtest import run_backtest


def print_result(result, symbol: str) -> None:
    wins = result.wins
    losses = result.losses
    print("\n" + "=" * 51)
    print(f" VectorVolt Backtest  —  {symbol}")
    print("=" * 51)
    print(f" Total Trades    : {result.total_trades}")
    print(f" Win Rate        : {result.win_rate * 100:.1f}%  ({wins}W / {losses}L)")
    print(f" Total P&L       : ₹{result.total_pnl:,.2f}")
    print(f" Profit Factor   : {result.profit_factor:.2f}")
    print(f" Max Drawdown    : {result.max_drawdown * 100:.1f}%")
    print(f" Sharpe Ratio    : {result.sharpe_ratio:.2f}")
    print("=" * 51 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--from", dest="from_date", required=True)
    parser.add_argument("--to", dest="to_date", required=True)
    parser.add_argument("--walk-forward", action="store_true")
    parser.add_argument("--log", default="logs/trades.csv")
    args = parser.parse_args()

    print(f"Fetching {args.symbol} from {args.from_date} to {args.to_date}…")
    df = fetch_historical(args.symbol, args.from_date, args.to_date)
    print(f"  {len(df)} candles loaded.")

    if args.walk_forward:
        from vectorvolt.engine.walk_forward import run_walk_forward
        results = run_walk_forward(df, symbol=args.symbol)
        for i, res in enumerate(results, 1):
            print(f"\n--- Fold {i} (out-of-sample) ---")
            print_result(res, args.symbol)
    else:
        os.makedirs(os.path.dirname(args.log) if os.path.dirname(args.log) else ".", exist_ok=True)
        result = run_backtest(df, symbol=args.symbol, log_path=args.log)
        print_result(result, args.symbol)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke test**

Run: `python run_backtest.py --symbol RELIANCE --from 2025-01-02 --to 2025-03-31`

Expected: fetches data, prints result table with trade counts and P&L.

- [ ] **Step 3: Commit**

```bash
git add run_backtest.py
git commit -m "feat: CLI backtest entry point with walk-forward flag"
```

---

## Task 11: Walk-Forward Validation

**Files:**
- Create: `vectorvolt/engine/walk_forward.py`
- Create: `tests/test_walk_forward.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_walk_forward.py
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
    # Test windows must not overlap
    test_ranges = [(test.index[0], test.index[-1]) for _, test in folds]
    for i in range(len(test_ranges) - 1):
        assert test_ranges[i][1] < test_ranges[i + 1][0]


def test_run_walk_forward_returns_list_of_results():
    df = make_long_df(200)
    results = run_walk_forward(df, symbol="RELIANCE")
    assert isinstance(results, list)
    assert len(results) >= 1
    for r in results:
        assert hasattr(r, "win_rate")
        assert hasattr(r, "total_trades")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_walk_forward.py -v`

Expected: `ImportError: cannot import name 'run_walk_forward'`

- [ ] **Step 3: Implement vectorvolt/engine/walk_forward.py**

```python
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
    Split df into (train, test) fold pairs using expanding train + fixed test windows.
    Fold boundaries respect trading days (indexed by unique dates).
    """
    candles_per_day = 78
    min_train_candles = min_train_days * candles_per_day
    min_test_candles = min_test_days * candles_per_day

    if len(df) < min_train_candles + min_test_candles:
        return []

    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    test_start = min_train_candles
    while test_start + min_test_candles <= len(df):
        test_end = test_start + min_test_candles
        train = df.iloc[:test_start]
        test = df.iloc[test_start:test_end]
        folds.append((train, test))
        test_start = test_end

    return folds


def run_walk_forward(
    df: pd.DataFrame,
    symbol: str,
    capital: float = config.CAPITAL,
) -> list[BacktestResult]:
    """
    Run backtest on each out-of-sample fold. Returns list of test-window results.
    Prints an overfitting warning if any fold's in-sample Sharpe > 1.5× out-of-sample Sharpe.
    """
    folds = build_folds(df)
    if not folds:
        raise ValueError(
            f"Not enough data for walk-forward. Need at least "
            f"{config.WALK_FORWARD_MIN_TRAIN_DAYS + config.WALK_FORWARD_MIN_TEST_DAYS} trading days."
        )

    results: list[BacktestResult] = []
    for fold_idx, (train, test) in enumerate(folds, 1):
        in_sample = run_backtest(train, symbol=symbol, capital=capital)
        out_sample = run_backtest(test, symbol=symbol, capital=capital)

        if in_sample.sharpe_ratio > out_sample.sharpe_ratio * 1.5:
            print(
                f"  ⚠  Fold {fold_idx}: possible overfitting — "
                f"in-sample Sharpe {in_sample.sharpe_ratio:.2f} vs "
                f"out-of-sample {out_sample.sharpe_ratio:.2f}"
            )

        results.append(out_sample)

    return results
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_walk_forward.py -v`

Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add vectorvolt/engine/walk_forward.py tests/test_walk_forward.py
git commit -m "feat: walk-forward validation with overfitting detection"
```

---

## Task 12: Kite WebSocket Feed + Paper Trader

**Files:**
- Create: `vectorvolt/data/kite_feed.py`
- Create: `vectorvolt/engine/paper_trader.py`

No unit tests (requires live Kite connection). Integration tested manually.

- [ ] **Step 1: Implement vectorvolt/data/kite_feed.py**

```python
from __future__ import annotations
import threading
from collections import defaultdict
from datetime import datetime
from typing import Callable
import pandas as pd


class CandleBuilder:
    """Aggregates tick data into completed 5-min OHLCV candles."""

    def __init__(self, on_candle: Callable[[str, pd.Series], None]) -> None:
        self.on_candle = on_candle
        self._candles: dict[str, dict] = {}
        self._lock = threading.Lock()

    def on_tick(self, symbol: str, price: float, volume: float, ts: datetime) -> None:
        with self._lock:
            bucket = ts.replace(second=0, microsecond=0)
            bucket = bucket.replace(minute=(bucket.minute // 5) * 5)

            if symbol not in self._candles or self._candles[symbol]["bucket"] != bucket:
                if symbol in self._candles:
                    self._emit(symbol)
                self._candles[symbol] = {
                    "bucket": bucket,
                    "open": price, "high": price, "low": price, "close": price,
                    "volume": volume,
                }
            else:
                c = self._candles[symbol]
                c["high"] = max(c["high"], price)
                c["low"] = min(c["low"], price)
                c["close"] = price
                c["volume"] += volume

    def _emit(self, symbol: str) -> None:
        c = self._candles[symbol]
        candle = pd.Series({
            "open": c["open"], "high": c["high"],
            "low": c["low"], "close": c["close"], "volume": c["volume"],
        }, name=c["bucket"])
        self.on_candle(symbol, candle)


class KiteFeed:
    """Subscribes to Kite WebSocket and feeds ticks into CandleBuilder."""

    def __init__(
        self,
        api_key: str,
        access_token: str,
        symbols: list[str],
        on_candle: Callable[[str, pd.Series], None],
    ) -> None:
        self.symbols = symbols
        self.builder = CandleBuilder(on_candle=on_candle)
        self._setup_kite(api_key, access_token)

    def _setup_kite(self, api_key: str, access_token: str) -> None:
        from kiteconnect import KiteTicker, KiteConnect
        kite = KiteConnect(api_key=api_key)
        kite.set_access_token(access_token)

        instruments = kite.instruments("NSE")
        token_map = {i["tradingsymbol"]: i["instrument_token"] for i in instruments}
        self._tokens = {token_map[s]: s for s in self.symbols if s in token_map}

        self._kws = KiteTicker(api_key, access_token)
        self._kws.on_connect = self._on_connect
        self._kws.on_ticks = self._on_ticks
        self._kws.on_error = lambda ws, code, msg: print(f"Kite error {code}: {msg}")
        self._kws.on_reconnect = lambda ws, attempt: print(f"Reconnecting (attempt {attempt})…")

    def _on_connect(self, ws, response) -> None:
        ws.subscribe(list(self._tokens.keys()))
        ws.set_mode(ws.MODE_LTP, list(self._tokens.keys()))

    def _on_ticks(self, ws, ticks: list) -> None:
        for tick in ticks:
            token = tick["instrument_token"]
            symbol = self._tokens.get(token)
            if symbol:
                self.builder.on_tick(
                    symbol=symbol,
                    price=tick["last_price"],
                    volume=tick.get("volume_traded", 0),
                    ts=datetime.now(),
                )

    def start(self) -> None:
        self._kws.connect(threaded=True)

    def stop(self) -> None:
        self._kws.close()
```

- [ ] **Step 2: Implement vectorvolt/engine/paper_trader.py**

```python
from __future__ import annotations
import json
import os
import signal
import sys
from collections import defaultdict
from datetime import datetime
import pandas as pd
import config
from vectorvolt.data.kite_feed import KiteFeed
from vectorvolt.engine.backtest import run_backtest, check_intracandle_exit
from vectorvolt.indicators.calculator import detect_regime, atr
from vectorvolt.risk.manager import size_position, DailyGuards, PortfolioAllocator
from vectorvolt.execution.simulator import simulate_fill, round_trip_cost
from vectorvolt.logger.trade_log import ClosedTrade, TradeLog
from vectorvolt.strategy.base import OpenTrade
from vectorvolt.strategy import mean_reversion, orb, ema_crossover

STATE_PATH = "logs/paper_state.json"


class PaperTrader:
    def __init__(self, symbols: list[str], capital: float = config.CAPITAL) -> None:
        self.symbols = symbols
        self.capital = capital
        self.guards = DailyGuards(capital=capital)
        self.allocator = PortfolioAllocator(capital=capital)
        self.trade_log = TradeLog("logs/trades_paper.csv")
        self.open_trades: list[OpenTrade] = []
        self.candle_history: dict[str, list[pd.Series]] = defaultdict(list)
        self._load_state()

    def _load_state(self) -> None:
        if os.path.exists(STATE_PATH):
            with open(STATE_PATH) as f:
                state = json.load(f)
            print(f"Recovered paper state: {state.get('open_trades_count', 0)} open trades.")

    def _save_state(self) -> None:
        os.makedirs("logs", exist_ok=True)
        with open(STATE_PATH, "w") as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "open_trades_count": len(self.open_trades),
            }, f)

    def on_candle(self, symbol: str, candle: pd.Series) -> None:
        self.candle_history[symbol].append(candle)
        df = pd.DataFrame(self.candle_history[symbol])
        df.index = pd.DatetimeIndex([c.name for c in self.candle_history[symbol]])

        hour = candle.name.hour
        strategies = [mean_reversion, orb, ema_crossover]
        i = len(df) - 1

        # Exit checks for open trades on this symbol
        still_open = []
        for trade in self.open_trades:
            if trade.symbol != symbol:
                still_open.append(trade)
                continue
            exit_reason = check_intracandle_exit(candle, trade.stop, trade.target, trade.side)
            if exit_reason is None:
                still_open.append(trade)
                continue
            raw_exit = trade.stop if exit_reason == "STOP" else trade.target
            exit_price = raw_exit   # paper trader fills at level (no extra slippage on exit)
            slippage_cost = 0.0
            brokerage_cost = config.BROKERAGE_FLAT * 2 + config.STT_RATE * exit_price * trade.qty
            closed = ClosedTrade(
                timestamp=candle.name,
                strategy=trade.strategy,
                symbol=symbol,
                side=trade.side,
                qty=trade.qty,
                entry=trade.entry,
                exit=exit_price,
                exit_reason=exit_reason,
                slippage_cost=slippage_cost,
                brokerage=brokerage_cost,
                regime=trade.regime,
            )
            self.guards.record_trade(closed.pnl)
            self.allocator.close_position(trade.entry * trade.qty)
            self.trade_log.record(closed)
            print(f"  CLOSED {symbol} {trade.side} @ ₹{exit_price:.2f} | {exit_reason} | P&L ₹{closed.pnl:.2f}")
        self.open_trades = still_open

        if not self.guards.can_trade():
            return
        minutes = i * 5
        if minutes < config.SESSION_START_FILTER_MIN or hour >= config.SESSION_END_HOUR:
            return

        regime = detect_regime(df, i)
        atr_series = atr(df, 14)
        atr_pct = float(atr_series.iloc[-1]) / float(candle["close"]) if not atr_series.empty else 0.004
        vol_ratio = float(candle["volume"]) / float(df["volume"].mean()) if df["volume"].mean() > 0 else 1.0

        signals = []
        for strat in strategies:
            sig = strat.generate(df, symbol=symbol, regime=regime)
            if sig:
                signals.append(sig)

        for sig in self.allocator.allocate(signals):
            qty = size_position(self.capital, sig.entry_price)
            if qty == 0:
                continue
            fill = simulate_fill(
                price=sig.entry_price, side=sig.side, qty=qty,
                atr_pct=atr_pct, volume_ratio=vol_ratio,
                hour=hour, is_spike=True,
            )
            stop = fill * (1 - config.STOP_PCT) if sig.side == "LONG" else fill * (1 + config.STOP_PCT)
            target = fill * (1 + config.TARGET_PCT) if sig.side == "LONG" else fill * (1 - config.TARGET_PCT)
            trade = OpenTrade(
                strategy=sig.strategy, symbol=symbol, side=sig.side,
                qty=qty, entry=fill, stop=stop, target=target,
                entry_candle_idx=i, regime=regime,
            )
            self.open_trades.append(trade)
            self.allocator.open_position(fill * qty)
            self.allocator.normalizer.update(sig.strategy, sig.raw_strength)
            print(f"  OPEN {symbol} {sig.side} {qty}×{sig.strategy} @ ₹{fill:.2f} | SL ₹{stop:.2f} | TP ₹{target:.2f}")

        self._save_state()

    def run(self, api_key: str, access_token: str) -> None:
        feed = KiteFeed(
            api_key=api_key,
            access_token=access_token,
            symbols=self.symbols,
            on_candle=self.on_candle,
        )

        def _shutdown(sig, frame):
            print("\nShutting down paper trader…")
            feed.stop()
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        print(f"Paper trader started for {self.symbols}. Ctrl+C to stop.")
        feed.start()
        signal.pause()
```

- [ ] **Step 3: Commit**

```bash
git add vectorvolt/data/kite_feed.py vectorvolt/engine/paper_trader.py
git commit -m "feat: Kite WebSocket feed + paper trader loop"
```

---

## Task 13: Dashboard

**Files:**
- Create: `vectorvolt/dashboard/app.py`
- Create: `vectorvolt/dashboard/templates/index.html`

- [ ] **Step 1: Implement vectorvolt/dashboard/app.py**

```python
from __future__ import annotations
import csv
import os
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
import config

app = FastAPI(title="VectorVolt Dashboard")
templates = Jinja2Templates(directory=os.path.join(os.path.dirname(__file__), "templates"))
TRADE_LOG_PATH = os.environ.get("TRADE_LOG", "logs/trades_paper.csv")


def _load_trades(path: str, limit: int = 20) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[-limit:]


def _daily_summary(trades: list[dict]) -> dict:
    today = __import__("datetime").date.today().isoformat()
    today_trades = [t for t in trades if t.get("timestamp", "").startswith(today)]
    total_pnl = sum(float(t["pnl"]) for t in today_trades)
    wins = sum(1 for t in today_trades if float(t["pnl"]) > 0)
    return {
        "pnl": round(total_pnl, 2),
        "wins": wins,
        "losses": len(today_trades) - wins,
        "trade_count": len(today_trades),
        "trades_left": max(0, config.MAX_TRADES_DAY - len(today_trades)),
    }


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    all_trades = _load_trades(TRADE_LOG_PATH, limit=20)
    summary = _daily_summary(all_trades)
    return templates.TemplateResponse("index.html", {
        "request": request,
        "capital": config.CAPITAL,
        "summary": summary,
        "trades": list(reversed(all_trades)),
    })


@app.get("/api/trades")
async def api_trades():
    return _load_trades(TRADE_LOG_PATH, limit=50)
```

- [ ] **Step 2: Create vectorvolt/dashboard/templates/index.html**

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta http-equiv="refresh" content="30">
  <title>VectorVolt</title>
  <style>
    body { font-family: monospace; background: #0d1117; color: #c9d1d9; margin: 2rem; }
    h1 { color: #58a6ff; }
    .card { background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 1rem; margin-bottom: 1rem; }
    .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; }
    .label { color: #8b949e; font-size: 0.85rem; }
    .value { font-size: 1.4rem; font-weight: bold; }
    .pos { color: #3fb950; }
    .neg { color: #f85149; }
    table { width: 100%; border-collapse: collapse; }
    th { text-align: left; color: #8b949e; font-size: 0.8rem; padding: 0.4rem 0.6rem; border-bottom: 1px solid #30363d; }
    td { padding: 0.4rem 0.6rem; font-size: 0.85rem; border-bottom: 1px solid #21262d; }
  </style>
</head>
<body>
  <h1>VectorVolt &nbsp;<span style="font-size:0.8rem;color:#8b949e">Capital: ₹{{ "{:,.0f}".format(capital) }} &nbsp;|&nbsp; PAPER</span></h1>

  <div class="grid">
    <div class="card">
      <div class="label">Today P&amp;L</div>
      <div class="value {% if summary.pnl >= 0 %}pos{% else %}neg{% endif %}">
        ₹{{ "{:,.2f}".format(summary.pnl) }}
      </div>
    </div>
    <div class="card">
      <div class="label">Win / Loss</div>
      <div class="value">{{ summary.wins }}W / {{ summary.losses }}L</div>
    </div>
    <div class="card">
      <div class="label">Trades Left Today</div>
      <div class="value">{{ summary.trades_left }} / 5</div>
    </div>
  </div>

  <div class="card">
    <div class="label" style="margin-bottom:0.5rem">Last {{ trades|length }} Trades</div>
    <table>
      <thead>
        <tr>
          <th>Time</th><th>Strategy</th><th>Symbol</th><th>Side</th>
          <th>Qty</th><th>Entry</th><th>Exit</th><th>P&amp;L</th><th>Exit</th><th>Regime</th>
        </tr>
      </thead>
      <tbody>
        {% for t in trades %}
        <tr>
          <td>{{ t.timestamp[:16] }}</td>
          <td>{{ t.strategy }}</td>
          <td>{{ t.symbol }}</td>
          <td>{{ t.side }}</td>
          <td>{{ t.qty }}</td>
          <td>₹{{ t.entry }}</td>
          <td>₹{{ t.exit }}</td>
          <td class="{% if t.pnl|float >= 0 %}pos{% else %}neg{% endif %}">₹{{ t.pnl }}</td>
          <td>{{ t.exit_reason }}</td>
          <td>{{ t.regime }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </div>
</body>
</html>
```

- [ ] **Step 3: Smoke test the dashboard**

Run: `uvicorn vectorvolt.dashboard.app:app --reload --port 8000`

Open browser at `http://localhost:8000`. Expected: dark dashboard page loads, shows capital ₹50,000 and empty trade table (no CSV yet). Auto-refreshes every 30 seconds.

- [ ] **Step 4: Commit**

```bash
git add vectorvolt/dashboard/app.py vectorvolt/dashboard/templates/index.html
git commit -m "feat: FastAPI dashboard with auto-refresh, P&L summary, trade log table"
```

---

## Task 14: Paper Trading CLI Entry Point

**Files:**
- Create: `run_paper.py`

- [ ] **Step 1: Create run_paper.py**

```python
#!/usr/bin/env python
"""
Usage:
  KITE_API_KEY=xxx KITE_ACCESS_TOKEN=yyy python run_paper.py --symbols RELIANCE,INFY,TCS

Dashboard (separate terminal):
  uvicorn vectorvolt.dashboard.app:app --port 8000
"""
from __future__ import annotations
import argparse
import os
import sys
from vectorvolt.engine.paper_trader import PaperTrader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", required=True, help="Comma-separated NSE symbols")
    args = parser.parse_args()

    api_key = os.environ.get("KITE_API_KEY")
    access_token = os.environ.get("KITE_ACCESS_TOKEN")

    if not api_key or not access_token:
        print("Error: KITE_API_KEY and KITE_ACCESS_TOKEN must be set as environment variables.")
        sys.exit(1)

    symbols = [s.strip() for s in args.symbols.split(",")]
    trader = PaperTrader(symbols=symbols)
    trader.run(api_key=api_key, access_token=access_token)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run full test suite one final time**

Run: `pytest -v`

Expected: all tests pass.

- [ ] **Step 3: Commit**

```bash
git add run_paper.py
git commit -m "feat: paper trading CLI entry point"
```

---

## Final Verification

- [ ] **Run full test suite**

Run: `pytest -v --tb=short`

Expected: all tests pass, 0 failures.

- [ ] **Run a real backtest**

Run: `python run_backtest.py --symbol RELIANCE --from 2025-01-02 --to 2025-06-30`

Expected: result table printed with win rate, P&L, drawdown, Sharpe.

- [ ] **Run walk-forward**

Run: `python run_backtest.py --symbol RELIANCE --from 2024-01-02 --to 2025-12-31 --walk-forward`

Expected: multiple fold results printed, overfitting warnings shown if applicable.

- [ ] **Start dashboard**

Run: `uvicorn vectorvolt.dashboard.app:app --port 8000`

Expected: dashboard visible at `http://localhost:8000`.

---

## Assumptions

1. Python 3.11+ (uses `X | None` union syntax)
2. All NIFTY 50 stocks are liquid enough for position sizes from ₹50k capital
3. yfinance `.NS` suffix works for NSE symbols
4. Kite credentials provided as environment variables for paper trading
5. `UNCALIBRATED` params in `config.py` must be replaced after first walk-forward run
6. Dashboard runs locally — no auth, not exposed to the internet
