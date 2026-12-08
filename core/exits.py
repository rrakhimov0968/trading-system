"""Exit rules for the paper and live path, plus the backtest baseline.

The paper and live watchdog must use ``post_entry_rolling_low_exit``.
``baseline_rolling_20_day_low_exit`` is the original rule and is only for
backtests that still want that comparison.
"""
from datetime import datetime, timedelta, timezone
from typing import Optional, Sequence


ROLLING_LOW_BARS = 20
# A low this far under the entry is a failed mean reversion, not a normal dip.
ROLLING_LOW_FAILURE = 0.96


def baseline_rolling_20_day_low_exit(
    lows: Sequence[float],
    entry_price: float,
    *,
    window: int = ROLLING_LOW_BARS,
    failure_ratio: float = ROLLING_LOW_FAILURE,
) -> Optional[float]:
    """Original exit. The lowest low in the last ``window`` bars, including
    bars from before the position was opened.

    Named baseline for backtests. The paper and live path must not call this.
    Returns the low that would sell, or None.
    """
    if entry_price <= 0 or window <= 0:
        return None
    recent = [float(value) for value in list(lows)[-window:]]
    if not recent:
        return None
    recent_low = min(recent)
    if recent_low < entry_price * failure_ratio:
        return recent_low
    return None


def _as_utc(stamp: datetime) -> Optional[datetime]:
    """UTC instant. Naive values use the host clock, same as ``datetime.now()``."""
    try:
        if not isinstance(stamp, datetime):
            return None
        if stamp.tzinfo is not None:
            return stamp.astimezone(timezone.utc)
        offset = datetime.now().astimezone().utcoffset()
        if offset is None:
            offset = timedelta(0)
        return stamp.replace(tzinfo=timezone(offset)).astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def post_entry_rolling_low_exit(
    lows: Sequence[float],
    timestamps: Sequence[datetime],
    entry_price: float,
    opened_at: Optional[datetime],
    *,
    window: int = ROLLING_LOW_BARS,
    failure_ratio: float = ROLLING_LOW_FAILURE,
) -> Optional[float]:
    """Mean-reversion failure exit used by the paper and live path.

    Sell when a low printed after the position opened is more than 4% below
    the entry. Only the latest ``window`` bars are eligible, and a bar counts
    only when its timestamp is after the open. A price from before the open
    is the setup that got us in and must not trigger this exit. An unknown
    open time does not sell.
    """
    if opened_at is None or entry_price <= 0 or window <= 0:
        return None
    opened = _as_utc(opened_at)
    if opened is None:
        return None
    eligible = []
    for stamp, low in list(zip(timestamps, lows))[-window:]:
        instant = _as_utc(stamp)
        if instant is not None and instant > opened:
            eligible.append(float(low))
    if not eligible:
        return None
    recent_low = min(eligible)
    if recent_low < entry_price * failure_ratio:
        return recent_low
    return None
