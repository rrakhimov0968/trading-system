"""Bar cache reuse for SWING_MDD_V1.

Daily and minute bars stay in the RSI2 cache. Spec, ledger, and the scored
summary live in a separate multiple-days-down cache so the earlier ledgers
are left alone. Credentials are loaded only inside the Alpaca process helpers.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Sequence

from research.swing_ibs_v1.data import extend_daily
from research.swing_rsi2_v1.data_io import (
    CACHE as BAR_CACHE,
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

MDD_CACHE = Path.home() / ".cache" / "swing-mdd-v1"


def append_ledger(event: str, payload: dict, cache: Path = MDD_CACHE) -> None:
    _append_ledger(event, payload, cache=cache)


def ledger_has(event: str, spec_hash: str, cache: Path = MDD_CACHE) -> bool:
    return _ledger_has(event, spec_hash, cache=cache)


def extend_cached_daily(symbols: Sequence[str], cutoff: date, cache: Path = BAR_CACHE) -> dict:
    return extend_daily(symbols, cutoff, cache=cache)
