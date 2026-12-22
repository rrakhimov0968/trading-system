"""Locked SWING_IBS_V1 specification.

The hash covers this payload. Score the 2019+ window only after the same
hash has been written to the experiment ledger. IBS 0.2 is not searched.
"""
from __future__ import annotations

import hashlib
import json
from typing import Sequence

from research.swing_rsi2_v1.spec import FOLDS, GATES, MEDIAN_SUBMIT_DELAY_SECONDS

IBS_BUY_MAX = 0.2
WARMUP_CLOSES = 15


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
        "name": "SWING_IBS_V1",
        "direction": "long_only",
        "universe_sha256": universe_sha256,
        "symbols": list(symbols),
        "loaded_symbol_count": len(symbols),
        "signal_bars": "completed_daily_only",
        "ibs": "(close - low) / (high - low) on the completed daily bar",
        "ibs_skip": "high equals low",
        "entry": "IBS <= 0.2, tested as (close - low) <= 0.2 * (high - low) with 1e-12 float slack; no short side; no other IBS level is scored",
        "ibs_buy_max": IBS_BUY_MAX,
        "warmup_closes": WARMUP_CLOSES,
        "normal_exit": "market on the session after entry, first eligible bar after the submit delay",
        "hold": "one session: entry session counts as 1, exit on the following session",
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
    }


def spec_hash(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
