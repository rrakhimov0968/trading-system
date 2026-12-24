"""Locked SWING_D7_V1 specification.

The hash covers this payload. Score the 2019+ window only after the same
hash has been written to the experiment ledger. The 7-session lookback is
not searched. The published exit has no hold limit; the gated book uses
the 3-session cap, and an uncapped variant is not scored.
"""
from __future__ import annotations

import hashlib
import json
from typing import Sequence

from research.swing_rsi2_v1.spec import FOLDS, GATES, MEDIAN_SUBMIT_DELAY_SECONDS

LOOKBACK = 7
WARMUP_CLOSES = 200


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
        "name": "SWING_D7_V1",
        "direction": "long_only",
        "universe_sha256": universe_sha256,
        "symbols": list(symbols),
        "loaded_symbol_count": len(symbols),
        "signal_bars": "completed_daily_only",
        "lookback_sessions": LOOKBACK,
        "entry": (
            "close > SMA(200) AND close is the lowest close of the last 7 completed sessions, "
            "including today; a tie at that low still counts; no other lookback is scored"
        ),
        "warmup_closes": WARMUP_CLOSES,
        "normal_exit": (
            "first eligible bar of the session after a completed close that is the highest close "
            "of the last 7 completed sessions, including that day"
        ),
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
        "gated_model": "E2",
        "diagnostics": ["E0", "E1"],
        "parameter_search": False,
        "uncapped_exit_scored": False,
        "published_win_rate_is_evidence": False,
    }


def spec_hash(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
