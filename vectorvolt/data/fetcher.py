from __future__ import annotations
import os
import pandas as pd


def fetch_historical(
    symbol: str,
    from_date: str,
    to_date: str,
    interval: str = "5m",
) -> pd.DataFrame:
    """
    Fetch 5-min OHLCV data. Uses Kite Historical API if KITE_API_KEY and
    KITE_ACCESS_TOKEN env vars are set, else falls back to yfinance.

    Returns DataFrame with columns: open, high, low, close, volume
    and a DatetimeIndex.
    """
    kite_key = os.environ.get("KITE_API_KEY")
    kite_token = os.environ.get("KITE_ACCESS_TOKEN")

    if kite_key and kite_token:
        return _fetch_kite(symbol, from_date, to_date, kite_key, kite_token)
    return _fetch_yfinance(symbol, from_date, to_date, interval)


def _fetch_yfinance(symbol: str, from_date: str, to_date: str, interval: str) -> pd.DataFrame:
    import yfinance as yf

    ticker = f"{symbol}.NS"
    df = yf.download(ticker, start=from_date, end=to_date, interval=interval, progress=False)
    if df.empty:
        raise ValueError(f"No data returned from yfinance for {ticker}")

    df.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in df.columns]
    df = df[["open", "high", "low", "close", "volume"]].dropna()
    return df


def _fetch_kite(
    symbol: str,
    from_date: str,
    to_date: str,
    api_key: str,
    access_token: str,
) -> pd.DataFrame:
    from kiteconnect import KiteConnect

    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(access_token)

    instruments = kite.instruments("NSE")
    token_map = {i["tradingsymbol"]: i["instrument_token"] for i in instruments}
    if symbol not in token_map:
        raise ValueError(f"Symbol {symbol} not found on NSE via Kite")

    records = kite.historical_data(
        instrument_token=token_map[symbol],
        from_date=from_date,
        to_date=to_date,
        interval="5minute",
    )
    df = pd.DataFrame(records)
    df = df.rename(columns={"date": "datetime"}).set_index("datetime")
    df = df[["open", "high", "low", "close", "volume"]].dropna()
    return df
