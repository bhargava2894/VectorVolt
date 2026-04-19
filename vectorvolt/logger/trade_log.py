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
