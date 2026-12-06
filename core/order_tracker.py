"""Order tracking to prevent duplicate orders, persisted across restarts."""
from datetime import datetime, date
from pathlib import Path
from typing import Dict, Optional, Tuple
import json
import logging
import os
import threading

import pytz

logger = logging.getLogger(__name__)
ET = pytz.timezone("US/Eastern")


def _today_et() -> date:
    return datetime.now(ET).date()


class OrderTracker:
    """
    Track recent orders to prevent duplicates across iterations and restarts.

    - Enforces a per-symbol cooldown window.
    - Enforces a daily order cap reset on the US/Eastern calendar boundary.
    - Persists state to JSON on disk when a state_path is configured.
    """

    def __init__(
        self,
        cooldown_minutes: int = 1440,
        max_orders_per_day: int = 10,
        state_path: Optional[str] = "",
    ):
        self.cooldown_minutes = cooldown_minutes
        self.max_orders_per_day = max_orders_per_day
        self._lock = threading.Lock()
        self.last_order_time: Dict[str, datetime] = {}
        self.daily_order_count: Dict[str, int] = {}
        self.last_reset_date: date = _today_et()

        if state_path == "":
            env_path = os.getenv("ORDER_TRACKER_STATE_PATH", "state/order_tracker.json")
            self._state_path: Optional[Path] = Path(env_path) if env_path else None
        elif state_path is None:
            self._state_path = None
        else:
            self._state_path = Path(state_path)

        self._load_state()
        logger.info(
            f"OrderTracker initialized: {cooldown_minutes} min cooldown, "
            f"max {max_orders_per_day} orders/day"
        )

    def _load_state(self) -> None:
        if not self._state_path or not self._state_path.exists():
            return
        try:
            payload = json.loads(self._state_path.read_text())
            saved_date = payload.get("last_reset_date")
            if saved_date:
                self.last_reset_date = date.fromisoformat(saved_date)
            for sym, iso_ts in (payload.get("last_order_time") or {}).items():
                self.last_order_time[sym.upper()] = datetime.fromisoformat(iso_ts)
            for sym, cnt in (payload.get("daily_order_count") or {}).items():
                self.daily_order_count[sym.upper()] = int(cnt)
            self._reset_daily_count_if_needed()
        except Exception as e:
            logger.warning(f"Could not load OrderTracker state from {self._state_path}: {e}")

    def _save_state(self) -> None:
        if not self._state_path:
            return
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "last_reset_date": self.last_reset_date.isoformat(),
                "last_order_time": {k: v.isoformat() for k, v in self.last_order_time.items()},
                "daily_order_count": self.daily_order_count,
            }
            self._state_path.write_text(json.dumps(payload, indent=2))
        except Exception as e:
            logger.warning(f"Could not save OrderTracker state to {self._state_path}: {e}")

    def _reset_daily_count_if_needed(self) -> None:
        """Reset daily counter on the US/Eastern session boundary."""
        today = _today_et()
        if today > self.last_reset_date:
            self.daily_order_count.clear()
            self.last_reset_date = today
            self._save_state()
            logger.debug(f"Reset daily order count (new ET date: {today})")

    def can_place_order(self, symbol: str) -> Tuple[bool, Optional[str]]:
        """Check if an order can be placed (daily cap + per-symbol cooldown)."""
        with self._lock:
            self._reset_daily_count_if_needed()

            total_today = sum(self.daily_order_count.values())
            if total_today >= self.max_orders_per_day:
                reason = (
                    f"Daily order limit reached: {total_today}/{self.max_orders_per_day} orders today"
                )
                logger.warning(f"🚫 {reason}")
                return False, reason

            symbol_upper = symbol.upper()
            if symbol_upper not in self.last_order_time:
                return True, None

            last_time = self.last_order_time[symbol_upper]
            time_since = (datetime.now() - last_time).total_seconds() / 60

            if time_since < self.cooldown_minutes:
                reason = (
                    f"Cooldown active for {symbol}: "
                    f"{time_since:.0f} minutes since last order "
                    f"(need {self.cooldown_minutes} minutes)"
                )
                return False, reason

            return True, None

    def record_order(self, symbol: str) -> None:
        """Record that an order was placed for this symbol and persist to disk."""
        with self._lock:
            self._reset_daily_count_if_needed()

            symbol_upper = symbol.upper()
            self.last_order_time[symbol_upper] = datetime.now()
            self.daily_order_count[symbol_upper] = self.daily_order_count.get(symbol_upper, 0) + 1
            total_today = sum(self.daily_order_count.values())
            self._save_state()

            logger.info(
                f"Recorded order for {symbol_upper} at {self.last_order_time[symbol_upper]}. "
                f"Daily count: {total_today}/{self.max_orders_per_day}"
            )

    def track_position(self, symbol: str) -> None:
        """
        Start the cooldown for a position found at the broker during reconciliation.

        This is not an order this system placed today, so it does not count
        against the daily order cap. A symbol that is already tracked keeps
        its original timestamp.
        """
        with self._lock:
            symbol_upper = symbol.upper()
            if symbol_upper in self.last_order_time:
                return
            self.last_order_time[symbol_upper] = datetime.now()
            self._save_state()
            logger.info(
                f"Tracking existing broker position {symbol_upper} "
                "(cooldown only, daily order count unchanged)"
            )

    def clear_tracking(self, symbol: Optional[str] = None) -> None:
        """Clear cooldown tracking for a symbol or all symbols (preserves daily cap)."""
        with self._lock:
            if symbol:
                symbol_upper = symbol.upper()
                if symbol_upper in self.last_order_time:
                    del self.last_order_time[symbol_upper]
                    self._save_state()
                    logger.debug(f"Cleared tracking for {symbol_upper}")
            else:
                self.last_order_time.clear()
                self._save_state()
                logger.debug("Cleared all order tracking")
