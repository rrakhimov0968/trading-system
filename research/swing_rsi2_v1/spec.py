"""Locked SWING_RSI2_V1 specification.

The hash covers this payload. Score the 2019+ window only after the same
hash has been written to the experiment ledger.
"""
from __future__ import annotations

import hashlib
import json
from typing import Sequence

# Median seconds from 09:30 ET to the execution handler on sessions whose
# first iteration started within 15 minutes of the open. Measured 2026-12-15
# from logs/trading_system*.log before any held-out score. n=43.
# p25=116, p75=261, min=61, max=1503.
MEDIAN_SUBMIT_DELAY_SECONDS = 201

FOLDS = (
    ("2017H1", "2017-01-01", "2017-06-30"),
    ("2017H2", "2017-07-01", "2017-12-31"),
    ("2018H1", "2018-01-01", "2018-06-30"),
    ("2018H2", "2018-07-01", "2018-12-31"),
)

GATES = {
    "min_closed_trades": 300,
    "min_entry_sessions": 100,
    "bootstrap_block_sessions": 5,
    "bootstrap_draws": 2000,
    "bootstrap_seed": 20261215,
    "year_profit_share_max": 0.50,
    "breadth_years": ["2019", "2020", "2021", "2022", "2023", "2024", "2025"],
    "breadth_min_positive": 5,
    "drawdown_worse_allowance": 0.02,
    "fallback_trade_share_max": 0.05,
}


def build_spec(
    symbols: Sequence[str],
    *,
    starting_equity: float,
    cutoff: str,
    universe_sha256: str,
    submit_delay_seconds: int = MEDIAN_SUBMIT_DELAY_SECONDS,
) -> dict:
    """Canonical payload. Equity and cutoff are audit facts, not fitted values."""
    return {
        "name": "SWING_RSI2_V1",
        "direction": "long_only",
        "universe_sha256": universe_sha256,
        "symbols": list(symbols),
        "loaded_symbol_count": len(symbols),
        "signal_bars": "completed_daily_only",
        "entry": "close > SMA(200) AND Wilder RSI(2) < 5",
        "warmup_closes": 200,
        "normal_exit": "completed close > SMA(5), market on the next session's eligible bar",
        "hold_cap": "forced market on the bar 15 minutes before the close of session 3, entry session counts as 1",
        "stop": "tighter of 5 percent below the raw fill and 2 x Wilder ATR(14) from completed bars, fixed at entry, rounded to cents",
        "slow_book": "simple-average RSI(14) buy below 30, sell above 70, post-entry daily low more than 4 percent below the fill, resting stop 2 percent under the signal close",
        "sizing": "equity divided by loaded symbol count, whole shares, 20 percent equity cap, skip below 1 share",
        "daily_buy_cap": 10,
        "cap_order": "constituent list order, no re-ranking; in the combined book the slow book is placed first",
        "position_rules": "one position per symbol, no adds, no same-day re-entry",
        "risk_check": 0.02,
        "costs_bps_per_side": [5, 10],
        "commission": 0,
        "feed": "sip",
        "adjustment": "raw",
        "submit_delay_seconds": int(submit_delay_seconds),
        "starting_equity": round(float(starting_equity), 2),
        "heldout_start": "2019-01-01",
        "cutoff": cutoff,
        "folds": [list(item) for item in FOLDS],
        "bootstrap_seed": GATES["bootstrap_seed"],
        "gates": GATES,
        "pre_2016_diagnostic": False,
    }


def spec_hash(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
