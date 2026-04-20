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
from vectorvolt.engine.backtest import check_intracandle_exit
from vectorvolt.indicators.calculator import detect_regime, atr
from vectorvolt.risk.manager import size_position, DailyGuards, PortfolioAllocator
from vectorvolt.execution.simulator import simulate_fill, round_trip_cost
from vectorvolt.logger.trade_log import ClosedTrade, TradeLog
from vectorvolt.strategy.base import OpenTrade
from vectorvolt.strategy import orb, pullback

_STATE_PATH = "logs/paper_state.json"
_STRATEGIES = [orb, pullback]
TOP_SYMBOLS = ["BHARTIARTL", "MARUTI", "ICICIBANK", "RELIANCE", "TATASTEEL"]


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
        if os.path.exists(_STATE_PATH):
            with open(_STATE_PATH) as f:
                state = json.load(f)
            print(f"Recovered paper state: {state.get('open_trades_count', 0)} open trades.")

    def _save_state(self) -> None:
        os.makedirs("logs", exist_ok=True)
        with open(_STATE_PATH, "w") as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "open_trades_count": len(self.open_trades),
            }, f)

    def on_candle(self, symbol: str, candle: pd.Series) -> None:
        self.candle_history[symbol].append(candle)
        df = pd.DataFrame(self.candle_history[symbol])
        df.index = pd.DatetimeIndex([c.name for c in self.candle_history[symbol]])

        hour = candle.name.hour
        i = len(df) - 1

        # Exit checks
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
            brokerage_cost = config.BROKERAGE_FLAT * 2 + config.STT_RATE * raw_exit * trade.qty
            closed = ClosedTrade(
                timestamp=candle.name if isinstance(candle.name, datetime) else datetime.now(),
                strategy=trade.strategy, symbol=symbol, side=trade.side,
                qty=trade.qty, entry=trade.entry, exit=raw_exit,
                exit_reason=exit_reason, slippage_cost=0.0,
                brokerage=brokerage_cost, regime=trade.regime,
            )
            self.guards.record_trade(closed.pnl)
            self.allocator.close_position(trade.entry * trade.qty)
            self.trade_log.record(closed)
            print(f"  CLOSED {symbol} {trade.side} @ Rs.{raw_exit:.2f} | {exit_reason} | P&L Rs.{closed.pnl:.2f}")

        self.open_trades = still_open

        if not self.guards.can_trade():
            return
        if hour >= config.SESSION_END_HOUR:
            return
        session_open = candle.name.replace(hour=9, minute=15, second=0, microsecond=0)
        minutes_since_open = (candle.name - session_open).seconds // 60
        if minutes_since_open < config.SESSION_START_FILTER_MIN:
            return

        regime = detect_regime(df, i)
        atr_series = atr(df, 14)
        atr_pct = (
            float(atr_series.iloc[-1]) / float(candle["close"])
            if not atr_series.empty and float(candle["close"]) > 0 else 0.004
        )
        vol_mean = float(df["volume"].mean())
        vol_ratio = float(candle["volume"]) / vol_mean if vol_mean > 0 else 1.0

        signals = []
        for strat in _STRATEGIES:
            sig = strat.generate(df, symbol=symbol, regime=regime)
            if sig:
                signals.append(sig)

        for sig in self.allocator.allocate(signals):
            qty = size_position(self.capital, sig.entry_price)
            if qty == 0:
                continue
            fill = simulate_fill(
                price=sig.entry_price, side=sig.side, qty=qty,
                atr_pct=atr_pct, volume_ratio=vol_ratio, hour=hour, is_spike=True,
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
            print(f"  OPEN {symbol} {sig.side} {qty}x{sig.strategy} @ Rs.{fill:.2f} | SL Rs.{stop:.2f} | TP Rs.{target:.2f}")

        self._save_state()

    def run(self, api_key: str, access_token: str) -> None:
        feed = KiteFeed(
            api_key=api_key, access_token=access_token,
            symbols=self.symbols, on_candle=self.on_candle,
        )

        def _shutdown(sig, frame):
            print("\nShutting down paper trader...")
            feed.stop()
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)
        print(f"Paper trader started for {self.symbols}. Ctrl+C to stop.")
        feed.start()
        signal.pause()
