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
from vectorvolt.engine.backtest import run_backtest, BacktestResult


def print_result(result: BacktestResult, symbol: str) -> None:
    print("\n" + "=" * 51)
    print(f" VectorVolt Backtest  —  {symbol}")
    print("=" * 51)
    print(f" Total Trades    : {result.total_trades}")
    print(f" Win Rate        : {result.win_rate * 100:.1f}%  ({result.wins}W / {result.losses}L)")
    print(f" Total P&L       : Rs.{result.total_pnl:,.2f}")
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

    print(f"Fetching {args.symbol} from {args.from_date} to {args.to_date}...")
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
