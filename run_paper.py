#!/usr/bin/env python
"""
Usage:
  export KITE_API_KEY=your_api_key
  export KITE_ACCESS_TOKEN=your_access_token
  python run_paper.py
  python run_paper.py --symbols RELIANCE INFY TCS
  python run_paper.py --dashboard  # start dashboard alongside
"""
from __future__ import annotations
import argparse
import os
import threading
import uvicorn
import config
from vectorvolt.engine.paper_trader import PaperTrader

DEFAULT_SYMBOLS = ["BHARTIARTL", "MARUTI", "ICICIBANK", "RELIANCE", "TATASTEEL"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--dashboard", action="store_true", help="Start web dashboard on port 8000")
    args = parser.parse_args()

    api_key = os.environ.get("KITE_API_KEY", "")
    access_token = os.environ.get("KITE_ACCESS_TOKEN", "")
    if not api_key or not access_token:
        raise SystemExit("Set KITE_API_KEY and KITE_ACCESS_TOKEN environment variables.")

    if args.dashboard:
        def _serve():
            uvicorn.run("vectorvolt.dashboard.app:app", host="127.0.0.1", port=8000, log_level="warning")
        threading.Thread(target=_serve, daemon=True).start()
        print("Dashboard running at http://127.0.0.1:8000")

    print(f"Capital: Rs.{config.CAPITAL:,.0f}  |  Symbols: {args.symbols}")
    trader = PaperTrader(symbols=args.symbols, capital=config.CAPITAL)
    trader.run(api_key=api_key, access_token=access_token)


if __name__ == "__main__":
    main()
