"""Session equity baseline for the daily-loss gate.

The baseline is the first equity sample of a US/Eastern calendar day. It is
written to disk so a restart later the same day does not forget the open.
"""
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import pytz

ET = pytz.timezone("US/Eastern")


def _state_path() -> Path:
    return Path(os.getenv("RISK_STATE_PATH", "state/risk_session.json"))


def _today_et() -> str:
    return datetime.now(ET).date().isoformat()


def _read() -> dict:
    path = _state_path()
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _write(payload: dict) -> None:
    path = _state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def session_start_equity(current_equity: float) -> float:
    """Return today's starting equity, recording current_equity on the first sample."""
    if current_equity <= 0:
        raise ValueError("current equity must be positive to establish a session baseline")
    today = _today_et()
    data = _read()
    if data.get("date") == today and float(data.get("start_equity") or 0) > 0:
        return float(data["start_equity"])
    _write({"date": today, "start_equity": current_equity})
    return float(current_equity)


def daily_loss_fraction(current_equity: float) -> Optional[float]:
    """Loss since the session open, as a fraction of starting equity."""
    start = session_start_equity(current_equity)
    if start <= 0:
        return None
    return (start - current_equity) / start


def buys_blocked(current_equity: float, max_daily_loss: float) -> Tuple[bool, str]:
    """Block new buys when realized session loss reaches the configured limit."""
    if current_equity <= 0:
        return True, "Account equity is not positive"
    try:
        loss = daily_loss_fraction(current_equity)
    except (OSError, ValueError, TypeError) as exc:
        return True, f"Could not read the session equity baseline: {exc}"
    if loss is None:
        return True, "Session equity baseline is unavailable"
    if loss >= max_daily_loss:
        return (
            True,
            f"Session loss {loss:.2%} has reached the {max_daily_loss:.2%} daily limit",
        )
    return False, ""
