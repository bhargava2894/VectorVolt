# VectorVolt Trading Bot — Design Spec
**Date:** 2026-04-19
**Status:** Approved
**Capital:** ₹50,000
**Mode:** Backtest + Paper Trading (no live broker integration)

---

## 1. Project Overview

VectorVolt is a modular intraday mean-reversion and momentum trading system for NIFTY 50 stocks on 5-minute candles. It runs a three-strategy suite, a shared risk/execution layer, a pessimistic backtesting engine with walk-forward validation, a real-time paper trading loop via Zerodha Kite WebSocket, and a local web dashboard.

**Goals:**
- Expose real-world behavior honestly — not produce an optimistic backtest
- Reuse identical strategy/risk/execution code in both backtest and paper trader
- Calibrate risk rules from data, not arbitrary round numbers

**Non-goals:**
- Live order placement (no broker API writes)
- External alerting, notifications, or cloud deployment

---

## 2. Project Structure

```
VectorVolt/
├── vectorvolt/
│   ├── data/
│   │   ├── fetcher.py          # yfinance + Kite historical data (fallback logic)
│   │   └── kite_feed.py        # Kite WebSocket live tick → 5-min candle builder
│   ├── indicators/
│   │   └── calculator.py       # VWAP, EMA, ATR, volume spike, momentum slope
│   ├── strategy/
│   │   ├── mean_reversion.py   # Strategy 1
│   │   ├── orb.py              # Strategy 2: Opening Range Breakout
│   │   └── ema_crossover.py    # Strategy 3: 9/21 EMA Crossover
│   ├── risk/
│   │   └── manager.py          # Position sizing, daily guards, portfolio allocation
│   ├── engine/
│   │   ├── backtest.py         # Candle-by-candle backtest loop
│   │   ├── walk_forward.py     # Regime-aware walk-forward validation
│   │   └── paper_trader.py     # Real-time paper trading loop
│   ├── execution/
│   │   └── simulator.py        # Fat-tail slippage + brokerage simulation
│   ├── logger/
│   │   └── trade_log.py        # CSV + JSON structured trade logging
│   └── dashboard/
│       ├── app.py              # FastAPI app
│       └── templates/
│           └── index.html      # Single-page dashboard, auto-refresh 30s
├── config.py                   # Single source of truth for all parameters
├── run_backtest.py             # CLI entry: python run_backtest.py
├── run_paper.py                # CLI entry: python run_paper.py
├── logs/                       # Trade logs output directory
└── requirements.txt
```

---

## 3. Configuration (`config.py`)

All parameters in one place. Parameters marked `UNCALIBRATED` must be replaced after the first walk-forward run.

```python
CAPITAL          = 50_000          # INR
RISK_PER_TRADE   = 0.01            # 1% of capital
STOP_PCT         = 0.005           # 0.5% hard stop
TARGET_PCT       = 0.010           # 1.0% target
MAX_TRADES_DAY   = 5               # UNCALIBRATED
LOSS_STREAK_HALT = 3               # UNCALIBRATED
DAILY_LOSS_LIMIT = None            # derived: risk_per_trade * max_trades * 0.6
SESSION_END      = "15:00"         # no new entries after this
SESSION_START_FILTER = 15          # minutes to skip at open
SLIPPAGE_NORMAL_MEAN  = 0.0005
SLIPPAGE_NORMAL_STD   = 0.001
BROKERAGE_FLAT        = 20         # INR per order (Zerodha)
STT_RATE              = 0.00025    # 0.025% sell-side intraday
MAX_CONCURRENT_POS    = 2
MAX_CAPITAL_DEPLOYED  = 0.70       # 70% of capital max in open positions
ATR_TREND_THRESHOLD   = 0.008      # above → trending, disable mean reversion
ATR_FLAT_THRESHOLD    = 0.003      # below → flat, disable ORB + EMA
VOLUME_SPIKE_WINDOW   = 20         # rolling window for volume mean
VOLUME_SPIKE_MULT     = 2.0        # spike = latest volume > 2× rolling mean
MOMENTUM_CANDLES      = 3          # candles for slope calculation
EMA_FAST             = 9
EMA_SLOW             = 21
ORB_CANDLES          = 6           # first 6 × 5min = 30-min opening range
REGIME_LOOKBACK_DAYS = 60
WALK_FORWARD_MIN_TRAIN_DAYS = 60
WALK_FORWARD_MIN_TEST_DAYS  = 20
NORMALIZER_WINDOW    = 50          # rolling window for signal EV normalization
```

---

## 4. Indicators (`indicators/calculator.py`)

All functions are **pure** — they take a DataFrame slice of past candles only and return a scalar or Series. No side effects.

| Function | Description |
|---|---|
| `vwap(df)` | Cumulative intraday VWAP, resets each session |
| `volume_spike(df)` | True if `df.volume[-1] > VOLUME_SPIKE_MULT × rolling_mean(volume, VOLUME_SPIKE_WINDOW)` |
| `momentum_slope(df, n)` | Linear regression slope of last n close prices. Negative = bearish, positive = bullish |
| `ema(df, period)` | Standard EMA series |
| `atr(df, period)` | True range average |
| `detect_regime(df, idx)` | Rolling ATR percentile rank over past REGIME_LOOKBACK_DAYS. Returns `LOW_VOL`, `NORMAL`, `HIGH_VOL`. Strictly past-data only. |

---

## 5. Strategy Suite

All strategies output the same schema or `None`:
```python
@dataclass
class Signal:
    strategy:    str
    symbol:      str
    side:        Literal['LONG', 'SHORT']
    entry_price: float
    stop:        float
    target:      float
    raw_strength: float   # un-normalized, strategy-specific metric
```

### 5.1 Mean Reversion (`strategy/mean_reversion.py`)

**LONG entry** (all conditions must hold):
1. `(vwap - close) / vwap >= 0.015` — price ≥ 1.5% below VWAP
2. Last 3 momentum slopes are negative AND decreasing in magnitude:
   `slope[i-2] < slope[i-1] < slope[i] < 0` — bearish but slowing
3. `volume_spike == True`
4. Regime is `LOW_VOL` or `NORMAL` (disabled in `HIGH_VOL`)

**SHORT entry:** mirror of above with price ≥ 1.5% above VWAP, slopes positive but slowing.

`raw_strength = abs((vwap - close) / vwap)` — deviation from VWAP in percent.

Stop: `entry × (1 - STOP_PCT)` | Target: `entry × (1 + TARGET_PCT)`

### 5.2 Opening Range Breakout (`strategy/orb.py`)

- Opening range = high/low of first `ORB_CANDLES` (30 minutes)
- Only fires after the opening range is established
- **LONG:** close > ORB high + volume spike
- **SHORT:** close < ORB low + volume spike
- Stop: ORB midpoint | Target: entry ± (ORB range × 1.5)
- Disabled in `LOW_VOL` and `HIGH_VOL` regimes (no clean range in flat markets; too noisy in crisis)

`raw_strength = abs(close - orb_level) / orb_range`

### 5.3 EMA Crossover (`strategy/ema_crossover.py`)

- **LONG:** EMA(9) crosses above EMA(21) on current candle + volume spike
- **SHORT:** EMA(9) crosses below EMA(21) + volume spike
- Crossover detection: `ema_fast[i-1] <= ema_slow[i-1]` and `ema_fast[i] > ema_slow[i]`
- Disabled in `LOW_VOL` regime (crossovers are whipsaws in flat markets)

`raw_strength = abs(ema_fast[-1] - ema_slow[-1]) / close`

---

## 6. Risk Management (`risk/manager.py`)

### 6.1 Position Sizing

```python
risk_amount   = capital * RISK_PER_TRADE          # ₹500
stop_distance = entry_price * STOP_PCT            # ₹X
quantity      = floor(risk_amount / stop_distance)

if quantity < 1:             → skip (stock too expensive for risk budget)
if qty * entry_price > capital: → skip (cannot afford position)
```

### 6.2 Daily Guards

State resets at session open (9:15 AM IST). Evaluated before any trade entry:

| Guard | Rule | Derivation |
|---|---|---|
| Max trades/day | 5 | UNCALIBRATED — replace post walk-forward |
| Consecutive loss halt | 3 losses → session stop | UNCALIBRATED |
| Daily loss limit | `risk_per_trade × max_trades × 0.6` = ₹1,500 | Derived from sizing |
| Time cutoff | No entries after 15:00 IST | Hard rule |
| Session start filter | No entries in first 15 min | Hard rule |

`DAILY_LOSS_LIMIT` is computed from config, not hardcoded.

### 6.3 Portfolio-Level Allocation

When multiple signals fire on the same bar:

1. Normalize each signal's `raw_strength` within its strategy's rolling history using z-score → `tanh` bounded to [-1, 1]
2. Rank by normalized EV score descending
3. Greedy allocation: approve signals until `open_positions == MAX_CONCURRENT_POS` or `deployed_capital > capital × MAX_CAPITAL_DEPLOYED`
4. Signals not approved are discarded (not queued)

```python
ev_score(strategy, raw_strength):
    z = (raw_strength - rolling_mean) / rolling_std
    return tanh(z)   # [-1, 1], comparable across strategies
```

Normalizer requires ≥ 10 historical signals per strategy before scoring. Until then: score = 0.0, signal is deprioritized.

---

## 7. Execution Simulator (`execution/simulator.py`)

### 7.1 Slippage Model

Context-dependent jump-diffusion mixture:

```python
p_jump = 0.02  # base

if atr_pct > 0.015:   p_jump *= 3.0
elif atr_pct > 0.008: p_jump *= 1.5
if volume_ratio > 3:  p_jump *= 2.0
if hour in [9, 15]:   p_jump *= 2.0
if is_volume_spike:   multiply final slip × 1.4

p_jump = min(p_jump, 0.30)

# Draw:
r < (1-p_jump) × 0.92  → normal:       abs(N(0.0005, 0.001))
r < (1-p_jump)         → elevated:     U(0.003, 0.010)
else                   → catastrophic: U(0.015, 0.050)
```

### 7.2 Brokerage

- ₹20 flat per order (both entry and exit)
- STT: 0.1% of sell-side value only
- Round-trip cost: ~₹40 + STT

### 7.3 Fill Function

```python
simulate_fill(price, side, qty, atr_pct, volume_ratio, hour, is_spike, next_open)
→ actual_fill_price
```

Gap-through handling: if `next_open` already breaches the stop, fill at `next_open`, not at stop price.

---

## 8. Backtest Engine (`engine/backtest.py`)

### 8.1 Candle Loop (No Lookahead Bias)

```
for i in range(len(df)):
    indicators = calculate(df[:i+1])        # past data only
    regime     = detect_regime(df, i)       # past data only
    signals    = [s.generate(indicators, df[:i+1], regime) for s in strategies]
    approved   = portfolio.allocate(signals)

    for trade in open_trades:               # exit check on candle i+1 onward
        if i >= trade.entry_candle + 1:
            check_exit(df.iloc[i], trade)

    for sig in approved:                    # entry on candle i+1 open
        if i + 1 < len(df):
            fill = simulator.fill(..., next_open=df.iloc[i+1].open)
            open_trades.append(Trade(entry=fill, entry_candle=i+1, ...))
```

Signal on candle `i` → entry at candle `i+1` open → exits checked from candle `i+1` onward. No exceptions.

### 8.2 Intra-Candle Exit Logic

```python
bar_range = candle.high - candle.low

if sl_hit and tp_hit:
    if bar_range <= 0:
        # Completely flat candle — no intra-bar ordering possible, skip probabilistic logic
        return EXIT_STOP if sl_hit else EXIT_TARGET
    p_high_first = (candle.open - candle.low) / bar_range   # 0.0–1.0
    p_tp_first   = p_high_first if LONG else (1 - p_high_first)
    return EXIT_TARGET if random() < p_tp_first else EXIT_STOP
```

### 8.3 Backtest Output

```
═══════════════════════════════════════════
 VectorVolt Backtest Results
═══════════════════════════════════════════
 Period          : 2024-01-01 → 2025-12-31
 Capital         : ₹50,000
 Final Capital   : ₹56,230
 Total Return    : +12.46%
 Total Trades    : 87
 Win Rate        : 54.0%
 Avg Win         : ₹581
 Avg Loss        : ₹463
 Profit Factor   : 1.34
 Max Drawdown    : -5.8%
 Sharpe Ratio    : 1.28
 Avg Trades/Day  : 2.1
───────────────────────────────────────────
 Strategy Breakdown
 MeanRev  : 38 trades | 52.6% WR
 ORB      : 28 trades | 57.1% WR
 EMA Cross: 21 trades | 52.4% WR
───────────────────────────────────────────
 By Regime
 LOW_VOL  : Sharpe 1.61
 NORMAL   : Sharpe 1.19
 HIGH_VOL : Sharpe 0.42
═══════════════════════════════════════════
```

---

## 9. Walk-Forward Validation (`engine/walk_forward.py`)

### 9.1 Regime-Aware Folds

- Regime detected per candle using rolling ATR percentile (no HMM, no fitting, no lookahead)
- Fold boundaries avoid splitting mid-regime (max 15% of fold may cross a boundary)
- Min train window: 60 trading days | Min test window: 20 trading days

### 9.2 Per-Fold Process

```
1. Fit calibration on train window → derive UNCALIBRATED params
2. Run backtest on test window with calibrated params
3. Record metrics per fold and per regime
4. Flag overfitting if: in-sample Sharpe > out-of-sample Sharpe × 1.5
```

### 9.3 Reported Metrics

Average and std of test-window metrics across all folds. In-sample performance is shown for comparison only, never as headline.

---

## 10. Paper Trader (`engine/paper_trader.py`)

```
KiteFeed (WebSocket) → CandleBuilder (5-min) → same strategy/risk/execution pipeline
                                              → VirtualPortfolio (in-memory)
                                              → trade_log.py (append on each fill)
                                              → dashboard (reads log)
```

Virtual portfolio state persisted to `logs/paper_state.json` on every update. If process restarts mid-session, state is recovered.

---

## 11. Trade Log (`logger/trade_log.py`)

Appended to `logs/trades.csv` on every closed trade:

```
timestamp,strategy,symbol,side,qty,entry,exit,pnl,exit_reason,slippage_cost,brokerage,regime
2026-04-19 10:15,MeanRev,RELIANCE,LONG,3,2941.20,2970.60,87.40,TARGET,4.41,40.00,NORMAL
2026-04-19 10:45,ORB,INFY,SHORT,8,1823.40,1832.10,-69.60,STOP,2.92,40.00,HIGH_VOL
```

---

## 12. Dashboard (`dashboard/app.py`)

FastAPI serving a single HTML page. No React, no npm, no build step.

**Auto-refreshes every 30 seconds. Sections:**
- Header: capital, mode (BACKTEST / PAPER), session date
- Today's summary: P&L, win/loss, trades used/remaining, loss streak counter
- Open positions: symbol, side, entry, current SL, unrealized P&L
- Trade log table: last 20 closed trades
- Strategy breakdown: win rate per strategy today

---

## 13. Data Layer (`data/`)

### `fetcher.py`
- Primary: Zerodha Kite Historical API (requires `KITE_API_KEY`, `KITE_ACCESS_TOKEN` env vars)
- Fallback: `yfinance` (used automatically if Kite credentials absent)
- Returns: standardized `pd.DataFrame` with columns `[open, high, low, close, volume, datetime]`

### `kite_feed.py`
- Subscribes to Kite WebSocket for configured symbols
- Aggregates ticks into 5-min OHLCV candles
- On candle close: emits candle to paper trader loop

---

## 14. Assumptions

1. All NIFTY 50 stocks are liquid enough for the position sizes generated by ₹50k capital at 1% risk
2. Zerodha brokerage model: ₹20 flat per order, 0.1% STT sell-side
3. 5-min candles from yfinance are close enough to NSE data for backtesting (quality caveat acknowledged)
4. No dividend, corporate action, or index rebalancing adjustments
5. Single currency (INR), no FX risk
6. Paper trading assumes fills at simulated price — no real order book interaction

---

## 15. Known Failure Modes

| Scenario | Impact |
|---|---|
| Thin edge (profit factor ~1.3) | Small increase in real-world friction erases profit |
| Mean reversion in trending market | ATR filter mitigates but doesn't eliminate |
| Volume spike at open = crowded trade | Slippage multiplier accounts for this |
| Walk-forward overfitting flag | System raises it; human must decide |
| yfinance data gaps / stale prices | Fallback with warning log; no silent failure |
| Kite WebSocket disconnect mid-session | Reconnect with exponential backoff; open positions held |

---

## 16. Why Backtest ≠ Live Performance

1. **Slippage**: Even the fat-tail model is a proxy. Real fills depend on order book depth at the exact moment.
2. **Data quality**: yfinance aggregates adjusted prices. NSE tick data has a different microstructure.
3. **Execution timing**: Paper trader fires on candle close. Real execution has latency.
4. **Regime shift**: Walk-forward reduces but cannot eliminate the risk of parameters fitting a past regime that no longer exists.
5. **Behavioral drift**: The strategy itself, once known to market participants, changes the market it trades.

---

## 17. Entry Points

```bash
# Backtest
python run_backtest.py --symbol RELIANCE --from 2024-01-01 --to 2025-12-31

# Walk-forward
python run_backtest.py --symbol RELIANCE --walk-forward

# Paper trading
python run_paper.py --symbols RELIANCE,INFY,TCS

# Dashboard (auto-started by paper trader, or manually)
uvicorn vectorvolt.dashboard.app:app --reload --port 8000
```
