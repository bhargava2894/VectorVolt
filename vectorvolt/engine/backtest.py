from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np
import pandas as pd
import config
from vectorvolt.indicators.calculator import detect_regime, atr, resample_15min
from vectorvolt.strategy import mean_reversion, orb, ema_crossover, pullback, momentum_breakout, ml_signal
from vectorvolt.strategy import supertrend_strat
from vectorvolt.strategy import vwap_reversion
from vectorvolt.strategy.base import Signal, OpenTrade
from vectorvolt.risk.manager import size_position, DailyGuards, PortfolioAllocator
from vectorvolt.execution.simulator import simulate_fill
from vectorvolt.logger.trade_log import ClosedTrade, TradeLog

_STRATEGIES = [vwap_reversion]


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
    When both levels are within the candle range, uses open-position-within-range
    path probability to decide which hit first.
    Guard: flat bars (bar_range <= 0) skip probabilistic logic entirely.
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

    # Both hit — use path probability based on open's position within the bar
    bar_range = candle["high"] - candle["low"]
    if bar_range <= 0:
        return "STOP"  # flat bar: no ordering possible, pessimistic default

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
        if losses and sum(t.pnl for t in losses) != 0 else float("inf")
    )

    equity = capital
    peak = capital
    max_dd = 0.0
    for t in trades:
        equity += t.pnl
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak)
    result.max_drawdown = max_dd

    pnls = np.array([t.pnl for t in trades])
    if pnls.std() > 0:
        result.sharpe_ratio = float((pnls.mean() / pnls.std()) * math.sqrt(252))

    return result


def run_backtest(
    df: pd.DataFrame,
    symbol: str,
    capital: float = config.CAPITAL,
    log_path: str | None = None,
    resample: bool = True,
) -> BacktestResult:
    """
    Candle-by-candle backtest with strict no-lookahead discipline.
    Signal on candle i → entry fill at candle i+1 open → exits from candle i+1 onward.
    If resample=True, resamples 5-min input to 15-min before running.
    """
    if resample and not df.empty:
        df = resample_15min(df)
    guards = DailyGuards(capital=capital)
    allocator = PortfolioAllocator(capital=capital)
    trade_log = TradeLog(log_path) if log_path else None
    open_trades: list[OpenTrade] = []
    closed_trades: list[ClosedTrade] = []

    _current_date = None

    for i in range(len(df)):
        candle = df.iloc[i]
        hour = candle.name.hour if hasattr(candle.name, "hour") else 10
        past = df.iloc[: i + 1]

        # Reset daily guards at the start of each new trading day
        candle_date = candle.name.date() if hasattr(candle.name, "date") else None
        if candle_date and candle_date != _current_date:
            _current_date = candle_date
            guards.reset()

        # Exit checks — only for trades whose entry candle has passed
        still_open: list[OpenTrade] = []
        for trade in open_trades:
            if i < trade.entry_candle_idx:
                still_open.append(trade)
                continue

            exit_reason = check_intracandle_exit(candle, trade.stop, trade.target, trade.side)
            if exit_reason is None:
                still_open.append(trade)
                continue

            raw_exit = trade.stop if exit_reason == "STOP" else trade.target
            next_open = float(df.iloc[i + 1]["open"]) if i + 1 < len(df) else None
            atr_series = atr(past, 14)
            atr_pct = (
                float(atr_series.iloc[-1]) / float(candle["close"])
                if not atr_series.empty and float(candle["close"]) > 0 else 0.004
            )
            vol_mean = float(past["volume"].mean())
            vol_ratio = float(candle["volume"]) / vol_mean if vol_mean > 0 else 1.0

            exit_price = simulate_fill(
                price=raw_exit, side=trade.side, qty=trade.qty,
                atr_pct=atr_pct, volume_ratio=vol_ratio, hour=hour, is_spike=False,
                is_exit=True, stop_price=trade.stop, next_open=next_open,
            )
            slippage_cost = abs(exit_price - raw_exit) * trade.qty
            brokerage_cost = config.BROKERAGE_FLAT * 2 + config.STT_RATE * exit_price * trade.qty

            ts = candle.name if isinstance(candle.name, datetime) else datetime.now()
            closed = ClosedTrade(
                timestamp=ts, strategy=trade.strategy, symbol=trade.symbol,
                side=trade.side, qty=trade.qty, entry=trade.entry, exit=exit_price,
                exit_reason=exit_reason, slippage_cost=slippage_cost,
                brokerage=brokerage_cost, regime=trade.regime,
            )
            closed_trades.append(closed)
            guards.record_trade(closed.pnl)
            allocator.close_position(trade.entry * trade.qty)
            if trade_log:
                trade_log.record(closed)

        open_trades = still_open

        # Time filters and guards
        if i + 1 >= len(df):
            continue
        if not guards.can_trade():
            continue
        session_open = candle.name.replace(hour=9, minute=15, second=0, microsecond=0)
        minutes_since_open = (candle.name - session_open).seconds // 60
        if minutes_since_open < config.SESSION_START_FILTER_MIN:
            continue
        if hour >= config.SESSION_END_HOUR:
            continue

        # Generate signals using only past data
        regime = detect_regime(df, i)
        atr_series = atr(past, 14)
        atr_pct = (
            float(atr_series.iloc[-1]) / float(candle["close"])
            if not atr_series.empty and float(candle["close"]) > 0 else 0.004
        )
        vol_mean = float(past["volume"].mean())
        vol_ratio = float(candle["volume"]) / vol_mean if vol_mean > 0 else 1.0

        signals: list[Signal] = []
        for strat in _STRATEGIES:
            sig = strat.generate(past, symbol=symbol, regime=regime)
            if sig is not None:
                signals.append(sig)

        for sig in allocator.allocate(signals):
            qty = size_position(capital=capital, entry_price=sig.entry_price)
            if qty == 0:
                continue

            next_candle = df.iloc[i + 1]
            next_hour = next_candle.name.hour if hasattr(next_candle.name, "hour") else 10
            entry_fill = simulate_fill(
                price=float(next_candle["open"]), side=sig.side, qty=qty,
                atr_pct=atr_pct, volume_ratio=vol_ratio, hour=next_hour, is_spike=True,
            )
            # Use signal's own stop/target if provided; fall back to config pcts
            price_shift = entry_fill - sig.entry_price  # slippage adjustment
            if sig.stop and sig.target:
                stop = sig.stop + price_shift
                target = sig.target + price_shift
            elif sig.side == "LONG":
                stop = entry_fill * (1.0 - config.STOP_PCT)
                target = entry_fill * (1.0 + config.TARGET_PCT)
            else:
                stop = entry_fill * (1.0 + config.STOP_PCT)
                target = entry_fill * (1.0 - config.TARGET_PCT)

            open_trades.append(OpenTrade(
                strategy=sig.strategy, symbol=symbol, side=sig.side,
                qty=qty, entry=entry_fill, stop=stop, target=target,
                entry_candle_idx=i + 1, regime=regime,
            ))
            allocator.open_position(entry_fill * qty)
            allocator.normalizer.update(sig.strategy, sig.raw_strength)

    return _compute_metrics(closed_trades, capital)
