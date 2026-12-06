"""Write broker equity into the local equity curve."""
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _optional_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def record_equity(db_manager, account) -> None:
    """Snapshot one account reading. A database error does not stop the loop."""
    if db_manager is None or account is None:
        return
    equity = _optional_float(getattr(account, "equity", None))
    if equity is None:
        return
    try:
        db_manager.log_equity_snapshot(
            equity=equity,
            cash=_optional_float(getattr(account, "cash", None)),
            buying_power=_optional_float(getattr(account, "buying_power", None)),
        )
    except Exception as e:
        logger.warning(f"Could not record equity snapshot: {e}")
