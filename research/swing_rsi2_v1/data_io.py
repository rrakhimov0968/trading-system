"""Read-only Alpaca history cache.

Credentials are loaded inside this process and are never printed. Bar files
live outside the git checkout. This module does not submit orders.
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ET = ZoneInfo("America/New_York")
CACHE = Path.home() / ".cache" / "swing-rsi2-v1"
DAILY_START = datetime(2015, 1, 1, tzinfo=timezone.utc)


def _daily_end() -> datetime:
    """Midnight UTC on the current New York date, so today's unfinished SIP bar is not requested."""
    today = datetime.now(ET).date()
    return datetime(today.year, today.month, today.day, tzinfo=timezone.utc)


class _Limiter:
    def __init__(self, per_minute: float = 80.0):
        self.gap = 60.0 / per_minute
        self._next = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        if now < self._next:
            time.sleep(self._next - now)
        self._next = time.monotonic() + self.gap


def _scrub(text: str, secrets: Sequence[str]) -> str:
    cleaned = text
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "[redacted]")
    cleaned = re.sub(r"(?i)(api[_-]?key|secret)[=: ]+\S+", r"\1=[redacted]", cleaned)
    return cleaned[:400]


def _clients():
    from dotenv import load_dotenv
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.trading.client import TradingClient

    load_dotenv(Path("/Users/ravshan/trading-system/.env"))
    key = os.environ.get("ALPACA_API_KEY", "")
    secret = os.environ.get("ALPACA_SECRET_KEY", "")
    if not key or not secret:
        raise RuntimeError("Alpaca credentials are not available in the environment")
    trading = TradingClient(key, secret, paper=True)
    data = StockHistoricalDataClient(key, secret)
    for client in (trading, data):
        original = client._session.request

        def _limited(method, url, *args, _original=original, **kwargs):
            kwargs.setdefault("timeout", 30)
            return _original(method, url, *args, **kwargs)

        client._session.request = _limited
    return trading, data, (key, secret)


def read_account_equity() -> dict:
    """Paper equity, cash, and buying power. No account identifier."""
    trading, _data, secrets = _clients()
    try:
        account = trading.get_account()
        return {
            "equity": round(float(account.equity), 2),
            "cash": round(float(account.cash), 2),
            "buying_power": round(float(account.buying_power), 2),
            "as_of_et": datetime.now(ET).isoformat(timespec="seconds"),
            "paper": True,
        }
    except Exception as exc:
        raise RuntimeError(_scrub(str(exc), secrets)) from None


def _request(limiter: _Limiter, secrets: Sequence[str], func, *args):
    from alpaca.common.exceptions import APIError

    last = "request failed"
    for attempt in range(4):
        limiter.wait()
        try:
            return func(*args)
        except APIError:
            raise
        except Exception as exc:
            last = _scrub(str(exc), secrets)
            print(f"request {type(exc).__name__} attempt {attempt + 1}", flush=True)
            time.sleep(min(20, 2 * (attempt + 1)))
    raise RuntimeError(last)


def fetch_calendar(cache: Path = CACHE) -> List[dict]:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "calendar.json"
    if path.exists():
        return json.loads(path.read_text())
    from alpaca.trading.requests import GetCalendarRequest

    trading, _data, secrets = _clients()
    limiter = _Limiter()
    rows = []
    for year in range(2015, 2027):
        payload = _request(
            limiter,
            secrets,
            trading.get_calendar,
            GetCalendarRequest(start=f"{year}-01-01", end=f"{year}-12-31"),
        )
        for item in payload:
            day = item.date.date() if isinstance(item.date, datetime) else item.date
            rows.append(
                {
                    "day": day.isoformat(),
                    "open_minute": int(item.open.hour) * 60 + int(item.open.minute),
                    "close_minute": int(item.close.hour) * 60 + int(item.close.minute),
                }
            )
    path.write_text(json.dumps(rows))
    return rows


def _bar_day(ts: datetime) -> date:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(ET).date()


def fetch_daily(symbols: Sequence[str], cache: Path = CACHE) -> dict:
    """SIP raw daily bars. A symbol with an empty Alpaca response is left empty."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    cache.mkdir(parents=True, exist_ok=True)
    daily_dir = cache / "daily"
    daily_dir.mkdir(exist_ok=True)
    _trading, data, secrets = _clients()
    limiter = _Limiter()
    status = {}
    for symbol in symbols:
        path = daily_dir / f"{symbol}.parquet"
        if path.exists():
            status[symbol] = "cached"
            continue
        print(f"Daily {symbol}", flush=True)
        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Day,
            start=DAILY_START,
            end=_daily_end(),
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
        frame = pd.DataFrame(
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
        if frame.empty:
            status[symbol] = "alpaca_empty"
            frame.to_parquet(path, index=False)
            continue
        frame = frame.drop_duplicates("day", keep="last").sort_values("day")
        frame.to_parquet(path, index=False)
        status[symbol] = f"bars:{len(frame)}"
    return status


def fetch_yahoo(symbol: str, cache: Path = CACHE) -> bool:
    """Used only when Alpaca has no series at all. Marked in the cache filename."""
    import yfinance as yf

    path = cache / "daily" / f"{symbol}.parquet"
    ticker = symbol.replace(".", "-")
    frame = yf.download(ticker, start="2015-01-01", end="2026-12-16", auto_adjust=False, progress=False)
    if frame is None or len(frame) == 0:
        return False
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = [col[0] for col in frame.columns]
    out = pd.DataFrame(
        {
            "day": [ts.date().isoformat() for ts in frame.index],
            "open": frame["Open"].astype(float).to_numpy(),
            "high": frame["High"].astype(float).to_numpy(),
            "low": frame["Low"].astype(float).to_numpy(),
            "close": frame["Close"].astype(float).to_numpy(),
            "volume": frame["Volume"].astype(float).to_numpy(),
            "source": "yahoo",
        }
    )
    out.to_parquet(path, index=False)
    return True


def load_daily(symbol: str, cache: Path = CACHE) -> Optional[pd.DataFrame]:
    path = cache / "daily" / f"{symbol}.parquet"
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    if frame.empty:
        return frame
    return frame


def fetch_minutes(symbol: str, days: Sequence[date], calendar: Dict[str, dict], cache: Path = CACHE) -> int:
    """Cache regular-session SIP minute bars for the requested dates. Returns new requests."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    if not days:
        return 0
    folder = cache / "minutes" / symbol
    folder.mkdir(parents=True, exist_ok=True)
    missing = [day for day in sorted(set(days)) if not (folder / f"{day.isoformat()}.npz").exists()]
    if not missing:
        return 0
    _trading, data, secrets = _clients()
    limiter = _Limiter()
    requests = 0
    spans = _chunks(missing, 6)
    for span in spans:
        start = datetime.combine(span[0], datetime.min.time(), ET).astimezone(timezone.utc)
        end = datetime.combine(span[-1] + timedelta(days=1), datetime.min.time(), ET).astimezone(timezone.utc)
        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Minute,
            start=start,
            end=end,
            limit=10000,
            adjustment=Adjustment.RAW,
            feed=DataFeed.SIP,
        )
        response = _request(limiter, secrets, data.get_stock_bars, request)
        requests += 1
        rows = response.data.get(symbol) or []
        if len(rows) >= 10000 and len(span) > 1:
            for day in span:
                requests += _fetch_one_day(data, limiter, secrets, symbol, day, calendar, cache)
            continue
        _store_minutes(symbol, rows, calendar, cache)
        _mark_empty_days(symbol, span, cache)
    return requests


def _fetch_one_day(data, limiter, secrets, symbol, day, calendar, cache) -> int:
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    start = datetime.combine(day, datetime.min.time(), ET).astimezone(timezone.utc)
    end = datetime.combine(day + timedelta(days=1), datetime.min.time(), ET).astimezone(timezone.utc)
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Minute,
        start=start,
        end=end,
        limit=10000,
        adjustment=Adjustment.RAW,
        feed=DataFeed.SIP,
    )
    response = _request(limiter, secrets, data.get_stock_bars, request)
    _store_minutes(symbol, response.data.get(symbol) or [], calendar, cache)
    _mark_empty_days(symbol, [day], cache)
    return 1


def _mark_empty_days(symbol: str, days: Sequence[date], cache: Path) -> None:
    """A day with no regular-session prints is cached empty so it is not requested again."""
    folder = cache / "minutes" / symbol
    for day in days:
        path = folder / f"{day.isoformat()}.npz"
        if path.exists():
            continue
        np.savez_compressed(
            path,
            minute=np.zeros(0, dtype=np.int16),
            open=np.zeros(0),
            high=np.zeros(0),
            low=np.zeros(0),
            close=np.zeros(0),
        )


def _store_minutes(symbol: str, rows, calendar: Dict[str, dict], cache: Path) -> None:
    grouped: Dict[str, List] = {}
    for bar in rows:
        ts = bar.timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        local = ts.astimezone(ET)
        key = local.date().isoformat()
        session = calendar.get(key)
        if session is None:
            continue
        minute = local.hour * 60 + local.minute
        if not (session["open_minute"] <= minute < session["close_minute"]):
            continue
        grouped.setdefault(key, []).append((minute, float(bar.open), float(bar.high), float(bar.low), float(bar.close)))
    folder = cache / "minutes" / symbol
    folder.mkdir(parents=True, exist_ok=True)
    for key, items in grouped.items():
        items.sort()
        dedup = {}
        for item in items:
            dedup[item[0]] = item
        ordered = [dedup[minute] for minute in sorted(dedup)]
        array = np.array(ordered, dtype=np.float64)
        np.savez_compressed(
            folder / f"{key}.npz",
            minute=array[:, 0].astype(np.int16),
            open=array[:, 1],
            high=array[:, 2],
            low=array[:, 3],
            close=array[:, 4],
        )


def load_minutes(symbol: str, day: date, cache: Path = CACHE):
    from research.swing_rsi2_v1.simulate import MinuteBars

    path = cache / "minutes" / symbol / f"{day.isoformat()}.npz"
    if not path.exists():
        return None
    with np.load(path) as blob:
        return MinuteBars(blob["minute"], blob["open"], blob["high"], blob["low"], blob["close"])


def _chunks(days: Sequence[date], size: int) -> List[List[date]]:
    ordered = sorted(set(days))
    spans: List[List[date]] = []
    current: List[date] = []
    for day in ordered:
        if current and (day - current[-1]).days > 4:
            spans.append(current)
            current = []
        current.append(day)
        if len(current) >= size:
            spans.append(current)
            current = []
    if current:
        spans.append(current)
    return spans


def quote_spot_check(samples: Sequence[dict]) -> dict:
    """Compare a submit-time ask with the minute-bar limit proxy. Does not change fills."""
    if not samples:
        return {"compared": 0}
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockQuotesRequest

    _trading, data, secrets = _clients()
    limiter = _Limiter()
    gaps = []
    errors = 0
    for sample in samples:
        start = sample["submit"]
        request = StockQuotesRequest(
            symbol_or_symbols=sample["symbol"],
            start=start,
            end=start + timedelta(seconds=20),
            limit=20,
            feed=DataFeed.SIP,
        )
        try:
            response = _request(limiter, secrets, data.get_stock_quotes, request)
        except Exception:
            errors += 1
            if errors >= 3 and not gaps:
                return {"compared": 0, "errors": errors, "note": "historical quotes were not available"}
            continue
        quotes = response.data.get(sample["symbol"]) or []
        ask = next((float(quote.ask_price) for quote in quotes if getattr(quote, "ask_price", 0)), None)
        if ask is None or sample["limit"] <= 0:
            continue
        gaps.append((ask - sample["limit"]) / sample["limit"] * 10_000)
    if not gaps:
        return {"compared": 0, "errors": errors}
    values = np.array(gaps, dtype=float)
    return {
        "compared": int(len(values)),
        "errors": errors,
        "mean_ask_minus_proxy_bps": float(values.mean()),
        "median_ask_minus_proxy_bps": float(np.median(values)),
    }


def write_manifest(payload: dict, cache: Path = CACHE) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "manifest.json").write_text(json.dumps(payload, indent=2, default=str))


def append_ledger(event: str, payload: dict, cache: Path = CACHE) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    row = {"event": event, "at_et": datetime.now(ET).isoformat(timespec="seconds"), **payload}
    with (cache / "ledger.jsonl").open("a") as handle:
        handle.write(json.dumps(row, default=str) + "\n")


def ledger_has(event: str, spec_hash: str, cache: Path = CACHE) -> bool:
    path = cache / "ledger.jsonl"
    if not path.exists():
        return False
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("event") == event and row.get("spec_hash") == spec_hash:
            return True
    return False
