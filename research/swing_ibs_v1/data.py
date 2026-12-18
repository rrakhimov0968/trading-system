"""Bar cache reuse for SWING_IBS_V1.

Daily and minute bars stay in the RSI2 cache. Spec, ledger, and the scored
summary live in a separate IBS cache so the RSI2 ledger is left alone.
Credentials are loaded only inside the Alpaca process helpers.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

import pandas as pd

from research.swing_rsi2_v1.data_io import (
    CACHE as BAR_CACHE,
    _Limiter,
    _bar_day,
    _clients,
    _daily_end,
    _request,
    append_ledger as _append_ledger,
    fetch_calendar,
    fetch_minutes,
    fetch_yahoo,
    ledger_has as _ledger_has,
    load_daily,
    load_minutes,
    quote_spot_check,
    read_account_equity,
)

IBS_CACHE = Path.home() / ".cache" / "swing-ibs-v1"


def append_ledger(event: str, payload: dict, cache: Path = IBS_CACHE) -> None:
    _append_ledger(event, payload, cache=cache)


def ledger_has(event: str, spec_hash: str, cache: Path = IBS_CACHE) -> bool:
    return _ledger_has(event, spec_hash, cache=cache)


def extend_daily(symbols: Sequence[str], cutoff: date, cache: Path = BAR_CACHE) -> dict:
    """Append SIP raw daily bars after the last cached day, through cutoff."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    daily_dir = cache / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)
    status = {}
    pending = []
    for symbol in symbols:
        frame = load_daily(symbol, cache=cache)
        if frame is None or frame.empty:
            pending.append(symbol)
            status[symbol] = "missing"
            continue
        last = date.fromisoformat(str(frame["day"].iloc[-1]))
        if last >= cutoff:
            status[symbol] = "cached"
            continue
        pending.append(symbol)
    if not pending:
        return status
    _trading, data, secrets = _clients()
    limiter = _Limiter()
    end = _daily_end()
    for symbol in pending:
        frame = load_daily(symbol, cache=cache)
        if frame is None or frame.empty:
            start = datetime(2015, 1, 1, tzinfo=timezone.utc)
            existing = pd.DataFrame(columns=["day", "open", "high", "low", "close", "volume"])
        else:
            last = date.fromisoformat(str(frame["day"].iloc[-1]))
            start = datetime(last.year, last.month, last.day, tzinfo=timezone.utc) + timedelta(days=1)
            existing = frame
        print(f"Daily extend {symbol}", flush=True)
        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
            limit=10000,
            adjustment=Adjustment.RAW,
            feed=DataFeed.SIP,
        )
        try:
            response = _request(limiter, secrets, data.get_stock_bars, request)
        except Exception as exc:
            status[symbol] = f"error:{exc}"
            continue
        rows = response.data.get(symbol) or []
        added = pd.DataFrame(
            [
                {
                    "day": _bar_day(bar.timestamp).isoformat(),
                    "open": float(bar.open),
                    "high": float(bar.high),
                    "low": float(bar.low),
                    "close": float(bar.close),
                    "volume": float(bar.volume or 0),
                }
                for bar in rows
            ]
        )
        if added.empty:
            status[symbol] = f"bars:{len(existing)}"
            continue
        merged = pd.concat([existing, added], ignore_index=True)
        merged = merged.drop_duplicates("day", keep="last").sort_values("day")
        merged = merged[merged["day"] <= cutoff.isoformat()]
        merged.to_parquet(daily_dir / f"{symbol}.parquet", index=False)
        status[symbol] = f"bars:{len(merged)}"
    return status
