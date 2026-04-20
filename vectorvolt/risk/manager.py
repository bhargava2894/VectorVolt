from __future__ import annotations
import math
from collections import defaultdict, deque
import numpy as np
import config
from vectorvolt.strategy.base import Signal


def size_position(capital: float, entry_price: float) -> int:
    """
    Returns quantity to trade. Returns 0 if position is unaffordable or qty < 1.

    Note: with CAPITAL=50_000, RISK_PER_TRADE=0.01, STOP_PCT=0.005 the formula
    yields qty * entry ≈ risk/stop_pct = 100_000, which exceeds 50k capital.
    Increase CAPITAL to ≥100_000 or adjust STOP_PCT/RISK_PER_TRADE in config.
    """
    risk_amount = capital * config.RISK_PER_TRADE
    stop_distance = entry_price * config.STOP_PCT
    if stop_distance <= 0:
        return 0
    qty = math.floor(risk_amount / stop_distance)
    if qty < 1:
        return 0
    max_qty = math.floor(capital / entry_price)
    qty = min(qty, max_qty)
    if qty < 1:
        return 0
    return qty


class DailyGuards:
    """Tracks per-session trade limits. Call reset() at session open (9:15 AM IST)."""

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
    """Selects signals to approve given open position and capital constraints."""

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
            qty = size_position(self.capital, sig.entry_price)
            if qty == 0:
                continue
            cost = qty * sig.entry_price
            remaining = self.capital * config.MAX_CAPITAL_DEPLOYED - self._deployed
            if cost > remaining and remaining >= sig.entry_price:
                qty = int(remaining // sig.entry_price)
                cost = qty * sig.entry_price
            if qty == 0:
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
