from __future__ import annotations
import numpy as np
import pandas as pd
import config
from vectorvolt.indicators.calculator import rsi, ema, atr, vwap, trend_ema
from vectorvolt.strategy.base import Signal

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    _SKLEARN = True
except ImportError:
    _SKLEARN = False

_MIN_TRAIN = 2000   # minimum candles before ML model trains
_RETRAIN_EVERY = 500
_model: RandomForestClassifier | None = None
_scaler: StandardScaler | None = None
_last_trained: int = 0
_MIN_PROBA = 0.52  # was 0.60 — RF on 5-min rarely exceeds 60% confidence


def _features(df: pd.DataFrame) -> np.ndarray:
    """Extract feature vector from last candle."""
    r = rsi(df, 14)
    e9 = ema(df, 9)
    e21 = ema(df, 21)
    e50 = trend_ema(df, 50)
    a = atr(df, 14)
    vw = vwap(df)

    close = df["close"]
    vol = df["volume"]

    feat = [
        float(r.iloc[-1]),
        float((close.iloc[-1] - e9.iloc[-1]) / close.iloc[-1]),
        float((e9.iloc[-1] - e21.iloc[-1]) / close.iloc[-1]),
        float((close.iloc[-1] - e50.iloc[-1]) / close.iloc[-1]),
        float(a.iloc[-1] / close.iloc[-1]),
        float((close.iloc[-1] - vw.iloc[-1]) / close.iloc[-1]),
        float(vol.iloc[-1] / vol.iloc[-21:-1].mean()) if len(vol) > 21 else 1.0,
        float((close.iloc[-1] - close.iloc[-6]) / close.iloc[-6]) if len(close) > 6 else 0.0,
        float((close.iloc[-1] - close.iloc[-13]) / close.iloc[-13]) if len(close) > 13 else 0.0,
        float(close.iloc[-1] > e50.iloc[-1]),  # trend flag
    ]
    return np.array(feat, dtype=float)


def _label(df: pd.DataFrame, i: int, forward: int = 6) -> int:
    """
    1 if price rises > TARGET_PCT in next `forward` candles,
    -1 if drops > STOP_PCT,
    0 otherwise.
    """
    if i + forward >= len(df):
        return 0
    entry = float(df["close"].iloc[i])
    future = df["close"].iloc[i+1:i+forward+1]
    if float(future.max()) >= entry * (1 + config.TARGET_PCT):
        return 1
    if float(future.min()) <= entry * (1 - config.STOP_PCT):
        return -1
    return 0


def _train(df: pd.DataFrame, up_to: int) -> None:
    global _model, _scaler, _last_trained
    if not _SKLEARN:
        return

    X, y = [], []
    start = max(55, up_to - 4000)
    for i in range(start, up_to - 10):
        try:
            feat = _features(df.iloc[:i+1])
            lbl = _label(df, i)
            if lbl != 0:
                X.append(feat)
                y.append(lbl)
        except Exception:
            continue

    if len(X) < 50:
        return

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(np.array(X))
    model = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=42)
    model.fit(X_scaled, y)
    _model = model
    _scaler = scaler
    _last_trained = up_to


def generate(df: pd.DataFrame, symbol: str, regime: str) -> Signal | None:
    global _last_trained

    if not _SKLEARN:
        return None
    # if model already pre-trained, only need enough candles for feature extraction
    min_needed = _MIN_TRAIN if _model is None else 55
    if len(df) < min_needed:
        return None

    idx = len(df) - 1
    if _model is None or (idx - _last_trained) >= _RETRAIN_EVERY:
        _train(df, idx)

    if _model is None:
        return None

    try:
        feat = _features(df).reshape(1, -1)
        feat_scaled = _scaler.transform(feat)
        pred = int(_model.predict(feat_scaled)[0])
        proba = float(_model.predict_proba(feat_scaled).max())
    except Exception:
        return None

    if proba < _MIN_PROBA:
        return None

    close = float(df["close"].iloc[-1])

    if pred == 1:
        return Signal(
            strategy="ML", symbol=symbol, side="LONG",
            entry_price=close,
            stop=close * (1 - config.STOP_PCT),
            target=close * (1 + config.TARGET_PCT),
            raw_strength=proba,
        )
    if pred == -1:
        return Signal(
            strategy="ML", symbol=symbol, side="SHORT",
            entry_price=close,
            stop=close * (1 + config.STOP_PCT),
            target=close * (1 - config.TARGET_PCT),
            raw_strength=proba,
        )
    return None
