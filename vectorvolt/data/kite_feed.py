from __future__ import annotations
import threading
from collections import defaultdict
from datetime import datetime
from typing import Callable
import pandas as pd


class CandleBuilder:
    """Aggregates tick data into completed 5-min OHLCV candles."""

    def __init__(self, on_candle: Callable[[str, pd.Series], None]) -> None:
        self.on_candle = on_candle
        self._candles: dict[str, dict] = {}
        self._lock = threading.Lock()

    def on_tick(self, symbol: str, price: float, volume: float, ts: datetime) -> None:
        with self._lock:
            bucket = ts.replace(second=0, microsecond=0)
            bucket = bucket.replace(minute=(bucket.minute // 5) * 5)

            if symbol not in self._candles or self._candles[symbol]["bucket"] != bucket:
                if symbol in self._candles:
                    self._emit(symbol)
                self._candles[symbol] = {
                    "bucket": bucket,
                    "open": price, "high": price, "low": price, "close": price,
                    "volume": volume,
                }
            else:
                c = self._candles[symbol]
                c["high"] = max(c["high"], price)
                c["low"] = min(c["low"], price)
                c["close"] = price
                c["volume"] += volume

    def _emit(self, symbol: str) -> None:
        c = self._candles[symbol]
        candle = pd.Series({
            "open": c["open"], "high": c["high"],
            "low": c["low"], "close": c["close"], "volume": c["volume"],
        }, name=c["bucket"])
        self.on_candle(symbol, candle)


class KiteFeed:
    """Subscribes to Kite WebSocket ticks and builds 5-min OHLCV candles."""

    def __init__(
        self,
        api_key: str,
        access_token: str,
        symbols: list[str],
        on_candle: Callable[[str, pd.Series], None],
    ) -> None:
        self.symbols = symbols
        self.builder = CandleBuilder(on_candle=on_candle)
        self._setup_kite(api_key, access_token)

    def _setup_kite(self, api_key: str, access_token: str) -> None:
        from kiteconnect import KiteTicker, KiteConnect
        kite = KiteConnect(api_key=api_key)
        kite.set_access_token(access_token)

        instruments = kite.instruments("NSE")
        token_map = {i["tradingsymbol"]: i["instrument_token"] for i in instruments}
        self._tokens = {token_map[s]: s for s in self.symbols if s in token_map}

        self._kws = KiteTicker(api_key, access_token)
        self._kws.on_connect = self._on_connect
        self._kws.on_ticks = self._on_ticks
        self._kws.on_error = lambda ws, code, msg: print(f"Kite error {code}: {msg}")
        self._kws.on_reconnect = lambda ws, attempt: print(f"Reconnecting (attempt {attempt})...")

    def _on_connect(self, ws, response) -> None:
        ws.subscribe(list(self._tokens.keys()))
        ws.set_mode(ws.MODE_LTP, list(self._tokens.keys()))

    def _on_ticks(self, ws, ticks: list) -> None:
        for tick in ticks:
            token = tick["instrument_token"]
            symbol = self._tokens.get(token)
            if symbol:
                self.builder.on_tick(
                    symbol=symbol,
                    price=tick["last_price"],
                    volume=tick.get("volume_traded", 0),
                    ts=datetime.now(),
                )

    def start(self) -> None:
        self._kws.connect(threaded=True)

    def stop(self) -> None:
        self._kws.close()
