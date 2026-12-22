"""Wilder indicators for the swing book, and the live simple RSI/ATR for the slow book."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.strategies.indicators import calculate_atr, calculate_rsi


def sma(close: np.ndarray, period: int) -> np.ndarray:
    """Simple moving average. The first finite value sits on the last input of the window."""
    values = np.asarray(close, dtype=np.float64)
    out = np.full(values.shape, np.nan, dtype=np.float64)
    if period <= 0 or len(values) < period:
        return out
    window = np.cumsum(values, dtype=np.float64)
    window[period:] = window[period:] - window[:-period]
    out[period - 1 :] = window[period - 1 :] / period
    return out


def wilder_rsi(close: np.ndarray, period: int = 2) -> np.ndarray:
    """Wilder RSI. Seeded with the simple average of the first `period` changes."""
    values = np.asarray(close, dtype=np.float64)
    out = np.full(values.shape, np.nan, dtype=np.float64)
    if period <= 0 or len(values) <= period:
        return out
    delta = np.diff(values)
    gain = np.clip(delta, 0.0, None)
    loss = np.clip(-delta, 0.0, None)
    avg_gain = float(np.mean(gain[:period]))
    avg_loss = float(np.mean(loss[:period]))
    out[period] = _rsi_from_averages(avg_gain, avg_loss)
    for i in range(period, len(delta)):
        avg_gain = (avg_gain * (period - 1) + gain[i]) / period
        avg_loss = (avg_loss * (period - 1) + loss[i]) / period
        out[i + 1] = _rsi_from_averages(avg_gain, avg_loss)
    return out


def wilder_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Wilder ATR. The seed is the simple average of the first `period` true ranges."""
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    out = np.full(close.shape, np.nan, dtype=np.float64)
    if period <= 0 or len(close) <= period:
        return out
    prev_close = close[:-1]
    true_range = np.maximum(high[1:] - low[1:], np.maximum(np.abs(high[1:] - prev_close), np.abs(low[1:] - prev_close)))
    atr = float(np.mean(true_range[:period]))
    out[period] = atr
    for i in range(period, len(true_range)):
        atr = (atr * (period - 1) + true_range[i]) / period
        out[i + 1] = atr
    return out


def simple_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """The live book's RSI: a simple average of gains and losses, not Wilder smoothing."""
    series = pd.Series(np.asarray(close, dtype=np.float64))
    return calculate_rsi(series, period=period).to_numpy(dtype=np.float64)


def simple_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """The live book's ATR: a simple average of true range."""
    frame = pd.DataFrame(
        {
            "high": np.asarray(high, dtype=np.float64),
            "low": np.asarray(low, dtype=np.float64),
            "close": np.asarray(close, dtype=np.float64),
        }
    )
    return calculate_atr(frame["high"], frame["low"], frame["close"], period=period).to_numpy(dtype=np.float64)


def _rsi_from_averages(avg_gain: float, avg_loss: float) -> float:
    if avg_loss == 0.0 and avg_gain == 0.0:
        return float("nan")
    if avg_loss == 0.0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))
