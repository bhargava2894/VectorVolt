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
