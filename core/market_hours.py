"""Market hours utilities for US stock exchanges."""
import pytz
from datetime import date, datetime, time, timedelta
from typing import Optional
import logging

logger = logging.getLogger(__name__)

# Full-day NYSE closures. Early closes are not listed; the clock still
# treats those sessions as open until 16:00, and the broker will queue
# orders that cannot fill after the early close.
_NYSE_HOLIDAYS = {
    # 2026
    datetime(2026, 1, 1).date(),
    datetime(2026, 1, 19).date(),
    datetime(2026, 2, 16).date(),
    datetime(2026, 4, 3).date(),
    datetime(2026, 5, 25).date(),
    datetime(2026, 6, 19).date(),
    datetime(2026, 7, 3).date(),
    datetime(2026, 9, 7).date(),
    datetime(2026, 11, 26).date(),
    datetime(2026, 12, 25).date(),
    # 2027
    datetime(2027, 1, 1).date(),
    datetime(2027, 1, 18).date(),
    datetime(2027, 2, 15).date(),
    datetime(2027, 3, 26).date(),
    datetime(2027, 5, 31).date(),
    datetime(2027, 6, 18).date(),
    datetime(2027, 7, 5).date(),
    datetime(2027, 9, 6).date(),
    datetime(2027, 11, 25).date(),
    datetime(2027, 12, 24).date(),
}


def is_trading_day(day: date) -> bool:
    """True for a weekday that is not a listed full-day NYSE holiday."""
    return day.weekday() < 5 and day not in _NYSE_HOLIDAYS


def previous_trading_day(day: date) -> date:
    """The last trading day strictly before `day`."""
    candidate = day - timedelta(days=1)
    while not is_trading_day(candidate):
        candidate -= timedelta(days=1)
    return candidate


def holiday_calendar_covers(day: date) -> bool:
    """False once `day` is past the last year in the holiday list above."""
    return day.year <= max(h.year for h in _NYSE_HOLIDAYS)


def oldest_acceptable_daily_bar_date(now: Optional[datetime] = None) -> date:
    """
    The oldest session a live daily series may end on and still be current.

    That is the last trading day before today in US/Eastern: Friday on a
    Monday, and the day before a holiday on the morning after it. Today's
    bar is never required, because it is unfinished during the session.
    """
    if now is None:
        now = datetime.now(pytz.UTC)
    today_et = now.astimezone(pytz.timezone("US/Eastern")).date()
    return previous_trading_day(today_et)


def is_market_open(exchange: str = "NYSE", now: Optional[datetime] = None) -> bool:
    """
    Check if US stock market is open (NYSE/NASDAQ hours).
    
    Hours: 9:30 AM inclusive to 4:00 PM exclusive, Eastern, Monday-Friday,
    excluding the full-day NYSE holidays listed in this module.
    
    Args:
        exchange: Exchange name (currently only NYSE/NASDAQ supported)
        now: Current datetime (UTC). If None, uses datetime.now(pytz.UTC)
    
    Returns:
        True if market is open, False otherwise
    """
    if now is None:
        now = datetime.now(pytz.UTC)
    
    # Convert to Eastern Time
    et = pytz.timezone("US/Eastern")
    now_et = now.astimezone(et)
    
    # Check if weekday (Monday=0, Friday=4)
    if now_et.weekday() >= 5:  # Saturday (5) or Sunday (6)
        return False

    if now_et.date() in _NYSE_HOLIDAYS:
        return False
    
    # The closing auction is not a time to submit a new market order.
    market_open = time(9, 30)   # 9:30 AM ET
    market_close = time(16, 0)  # 4:00 PM ET
    
    return market_open <= now_et.time() < market_close


def get_next_market_open(now: Optional[datetime] = None) -> datetime:
    """
    Calculate the next market opening time (9:30 AM ET on next weekday).
    
    Args:
        now: Current datetime (UTC). If None, uses datetime.now(pytz.UTC)
    
    Returns:
        Next market open datetime (UTC)
    """
    if now is None:
        now = datetime.now(pytz.UTC)
    
    et = pytz.timezone("US/Eastern")
    now_et = now.astimezone(et)
    
    # Start with today at 9:30 AM ET
    next_open = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
    
    # If today is a weekday and before 9:30 AM, market opens today
    if now_et.weekday() < 5 and now_et.time() < time(9, 30):
        return next_open.astimezone(pytz.UTC)
    
    # Otherwise, find next weekday
    days_to_add = 1
    while True:
        candidate = next_open + timedelta(days=days_to_add)
        if candidate.weekday() < 5:  # Monday-Friday
            return candidate.astimezone(pytz.UTC)
        days_to_add += 1


def get_next_market_close(now: Optional[datetime] = None) -> datetime:
    """
    Calculate the next market closing time (4:00 PM ET).
    
    Args:
        now: Current datetime (UTC). If None, uses datetime.now(pytz.UTC)
    
    Returns:
        Next market close datetime (UTC). If market is currently open,
        returns today's close. Otherwise, returns next weekday close.
    """
    if now is None:
        now = datetime.now(pytz.UTC)
    
    et = pytz.timezone("US/Eastern")
    now_et = now.astimezone(et)
    
    # Start with today at 4:00 PM ET
    next_close = now_et.replace(hour=16, minute=0, second=0, microsecond=0)
    
    # If market is open today (weekday and between 9:30-4:00), close is today
    if is_market_open(now=now):
        return next_close.astimezone(pytz.UTC)
    
    # Otherwise, find next weekday close
    # If today is a weekday but after 4 PM, move to next weekday
    if now_et.weekday() < 5 and now_et.time() >= time(16, 0):
        days_to_add = 1
    elif now_et.weekday() < 5 and now_et.time() < time(9, 30):
        # Before market opens today
        days_to_add = 0
    else:
        # Weekend
        days_to_add = 1
    
    while True:
        candidate = next_close + timedelta(days=days_to_add)
        if candidate.weekday() < 5:  # Monday-Friday
            return candidate.astimezone(pytz.UTC)
        days_to_add += 1


def get_market_status_message(now: Optional[datetime] = None) -> str:
    """
    Get a human-readable message about market status.
    
    Args:
        now: Current datetime (UTC). If None, uses datetime.now(pytz.UTC)
    
    Returns:
        Status message string
    """
    if now is None:
        now = datetime.now(pytz.UTC)
    
    et = pytz.timezone("US/Eastern")
    now_et = now.astimezone(et)
    
    if is_market_open(now=now):
        next_close = get_next_market_close(now=now)
        next_close_et = next_close.astimezone(et)
        return f"Market is OPEN. Closes at {next_close_et.strftime('%I:%M %p %Z')} on {next_close_et.strftime('%A, %B %d')}"
    else:
        next_open = get_next_market_open(now=now)
        next_open_et = next_open.astimezone(et)
        return f"Market is CLOSED. Opens at {next_open_et.strftime('%I:%M %p %Z')} on {next_open_et.strftime('%A, %B %d')}"

