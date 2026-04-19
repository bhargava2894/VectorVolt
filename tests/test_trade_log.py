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


def test_closed_trade_pnl_short():
    trade = ClosedTrade(
        timestamp=datetime(2026, 4, 19, 10, 45),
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
    # SHORT pnl: -(exit - entry) * qty - costs
    assert round(trade.pnl, 2) == round(-(1832.10 - 1823.40) * 8 - 2.92 - 40.0, 2)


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


def test_trade_log_appends_multiple():
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
        path = f.name
    try:
        log = TradeLog(path)
        for i in range(3):
            trade = ClosedTrade(
                timestamp=datetime(2026, 4, 19, 10 + i, 0),
                strategy="EMA",
                symbol="TCS",
                side="LONG",
                qty=2,
                entry=3500.0,
                exit=3535.0,
                exit_reason="TARGET",
                slippage_cost=1.75,
                brokerage=40.0,
                regime="NORMAL",
            )
            log.record(trade)
        with open(path) as f:
            lines = f.readlines()
        assert len(lines) == 4  # header + 3 rows
    finally:
        os.unlink(path)
