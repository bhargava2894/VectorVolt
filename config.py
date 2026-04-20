from __future__ import annotations

CAPITAL: float = 3_00_000.0
RISK_PER_TRADE: float = 0.01        # 1% of capital
STOP_PCT: float = 0.005             # 0.5% hard stop
TARGET_PCT: float = 0.0125          # 1.25% target — 1:2.5 reward/risk

MAX_TRADES_DAY: int = 5             # UNCALIBRATED — replace after walk-forward
LOSS_STREAK_HALT: int = 3           # UNCALIBRATED
DAILY_LOSS_LIMIT: float = CAPITAL * RISK_PER_TRADE * MAX_TRADES_DAY * 0.6  # = CAPITAL × 1% × MAX_TRADES_DAY × 60%

SESSION_START_FILTER_MIN: int = 15  # skip first N minutes after open
SESSION_END_HOUR: int = 15          # no new entries at or after 15:00

SLIPPAGE_NORMAL_MEAN: float = 0.0005
SLIPPAGE_NORMAL_STD: float = 0.001
BROKERAGE_FLAT: float = 20.0        # INR per order
STT_RATE: float = 0.00025           # 0.025% sell-side intraday

MAX_CONCURRENT_POS: int = 2
MAX_CAPITAL_DEPLOYED: float = 0.70  # fraction of CAPITAL allowed in open positions simultaneously

ATR_TREND_THRESHOLD: float = 4.0    # above → HIGH_VOL regime (disables mean reversion)
ATR_FLAT_THRESHOLD: float = 1.5     # below → LOW_VOL regime (disables ORB + EMA)

VOLUME_SPIKE_WINDOW: int = 20
VOLUME_SPIKE_MULT: float = 1.3

MOMENTUM_CANDLES: int = 3
EMA_FAST: int = 9
EMA_SLOW: int = 21
ORB_CANDLES: int = 6

REGIME_LOOKBACK_DAYS: int = 60
WALK_FORWARD_MIN_TRAIN_DAYS: int = 60
WALK_FORWARD_MIN_TEST_DAYS: int = 20
NORMALIZER_WINDOW: int = 50
