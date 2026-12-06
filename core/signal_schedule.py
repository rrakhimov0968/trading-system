"""Session-level schedule guard so daily-bar signals do not re-run every 60 seconds."""
from datetime import datetime
from pathlib import Path
from typing import Optional
import json
import logging
import os

import pytz

logger = logging.getLogger(__name__)
ET = pytz.timezone("US/Eastern")


class SignalSchedule:
    """Persists the last US/Eastern date on which daily signals were evaluated."""

    def __init__(self, state_path: Optional[str] = ""):
        if state_path == "":
            env_path = os.getenv("SIGNAL_SCHEDULE_STATE_PATH", "state/signal_schedule.json")
            self._path: Optional[Path] = Path(env_path) if env_path else None
        elif state_path is None:
            self._path = None
        else:
            self._path = Path(state_path)
        self._last_run_date: Optional[str] = self._load()

    def _load(self) -> Optional[str]:
        if not self._path or not self._path.exists():
            return None
        try:
            payload = json.loads(self._path.read_text())
            return payload.get("last_signal_date_et")
        except Exception as e:
            logger.warning(f"Could not read signal schedule state: {e}")
            return None

    def _save(self, session_date: str) -> None:
        if not self._path:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(
                json.dumps(
                    {
                        "last_signal_date_et": session_date,
                        "updated_at": datetime.now(ET).isoformat(),
                    },
                    indent=2,
                )
            )
        except Exception as e:
            logger.warning(f"Could not write signal schedule state: {e}")

    @staticmethod
    def today_et() -> str:
        return datetime.now(ET).date().isoformat()

    def should_run_daily(self, session_date: Optional[str] = None) -> bool:
        today = session_date or self.today_et()
        return self._last_run_date != today

    def mark_daily_run(self, session_date: Optional[str] = None) -> None:
        today = session_date or self.today_et()
        self._last_run_date = today
        self._save(today)
