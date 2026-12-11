"""Persist broker fills the loop did not submit itself.

A day-limit buy can fill after the signal pass, and its stop can fill later
while this process only sees the position disappear. Those fills still belong
in trade history. Order ids already stored with a price are left unchanged.
"""
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional
from zoneinfo import ZoneInfo
import logging

from models.audit import ExecutionResult
from models.signal import SignalAction, TradingSignal

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
# A name that shows up already filled was bought recently, not last quarter.
_NEW_POSITION_LOOKBACK = timedelta(hours=36)
# The stop that closed a tracked name fills after we started tracking it.
_CLOSE_LOOKBACK_SLACK = timedelta(minutes=1)


def record_broker_fills_for_reconciliation(db_manager, execution_agent, snapshot: Optional[dict]) -> int:
    """Write fills for positions that just opened or just left the broker book.

    Returns the number of new trade rows. Broker read failures are logged and
    do not raise, so reconciliation still finishes.
    """
    if db_manager is None or not snapshot:
        return 0
    recorded = 0
    opened = snapshot.get("opened_positions") or []
    closed = snapshot.get("closed_positions") or {}
    for symbol in opened:
        recorded += _record_matching_fills(
            db_manager,
            execution_agent,
            symbol,
            floor=_as_utc(datetime.now() - _NEW_POSITION_LOOKBACK),
            sides={"buy"},
        )
    for symbol, tracked_since in closed.items():
        floor = _as_utc(tracked_since) - _CLOSE_LOOKBACK_SLACK if tracked_since else None
        recorded += _record_matching_fills(
            db_manager,
            execution_agent,
            symbol,
            floor=floor,
            sides={"buy", "sell"},
            latest_sell_only=floor is None,
        )
    return recorded


def _record_matching_fills(
    db_manager,
    execution_agent,
    symbol: str,
    floor: Optional[datetime],
    sides: set,
    latest_sell_only: bool = False,
) -> int:
    try:
        orders = execution_agent.get_closed_orders(symbol)
    except Exception:
        logger.exception("Could not read closed orders for %s", symbol)
        return 0

    fills = [order for order in _flatten(orders) if _is_fill(order) and _side(order) in sides]
    if floor is not None:
        fills = [order for order in fills if _filled_at(order) and _filled_at(order) >= floor]
    if latest_sell_only:
        cutoff = _as_utc(datetime.now() - timedelta(days=2))
        sells = [
            order for order in fills
            if _side(order) == "sell" and _filled_at(order) and _filled_at(order) >= cutoff
        ]
        sells.sort(key=lambda order: _filled_at(order))
        fills = sells[-1:] if sells else []

    order_ids = [str(getattr(order, "id", "") or "") for order in fills]
    try:
        already = db_manager.executed_order_ids(order_ids)
    except Exception:
        logger.exception("Could not read stored fills for %s", symbol)
        return 0

    recorded = 0
    for order in fills:
        order_id = str(getattr(order, "id", "") or "")
        if not order_id or order_id in already:
            continue
        if _store_fill(db_manager, order):
            recorded += 1
            already.add(order_id)
    return recorded


def _store_fill(db_manager, order: Any) -> bool:
    filled_at = _filled_at(order)
    if filled_at is None:
        logger.warning("Broker fill for %s has no timestamp; not recording it", getattr(order, "symbol", ""))
        return False
    side = _side(order)
    action = SignalAction.BUY if side == "buy" else SignalAction.SELL
    qty = _float(getattr(order, "filled_qty", None))
    price = _float(getattr(order, "filled_avg_price", None))
    order_type = _text(order, "type", "order_type")
    stop_price = _float(getattr(order, "stop_price", None))
    # Naive America/New_York matches the signal timestamps already stored in trade history.
    when = filled_at.astimezone(ET).replace(tzinfo=None)
    kind = "stop fill" if order_type in {"stop", "stop_limit", "trailing_stop"} else "fill"
    signal = TradingSignal(
        symbol=str(getattr(order, "symbol", "") or ""),
        action=action,
        strategy_name="BrokerFill",
        confidence=1.0,
        timestamp=when,
        price=price,
        qty=qty,
        stop_loss=stop_price,
        reasoning=f"Broker {kind}",
        approved=True,
    )
    result = ExecutionResult(
        signal=signal,
        order_id=str(order.id),
        executed=True,
        execution_time=when,
        fill_price=price,
        filled_qty=qty,
        order_status="filled",
    )
    db_manager.log_trade(signal, execution_result=result)
    logger.info(
        "Recorded broker %s %s %s qty=%s price=%s at %s ET",
        kind,
        action.value,
        signal.symbol,
        qty,
        price,
        when.strftime("%Y-%m-%d %H:%M:%S"),
    )
    return True


def _flatten(orders: Iterable[Any]):
    for order in orders or []:
        yield order
        for leg in _flatten(getattr(order, "legs", None) or []):
            yield leg


def _is_fill(order: Any) -> bool:
    qty = _float(getattr(order, "filled_qty", None))
    price = _float(getattr(order, "filled_avg_price", None))
    return bool(qty and qty > 0 and price and price > 0 and getattr(order, "id", None))


def _side(order: Any) -> str:
    return _text(order, "side")


def _text(order: Any, *names: str) -> str:
    for name in names:
        raw = getattr(order, name, None)
        if raw is None:
            continue
        value = raw.value if hasattr(raw, "value") else raw
        if isinstance(value, str) and value:
            return value.lower()
    return ""


def _float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number == number and abs(number) != float("inf"):
        return number
    return None


def _filled_at(order: Any) -> Optional[datetime]:
    raw = getattr(order, "filled_at", None)
    if not isinstance(raw, datetime):
        return None
    return _as_utc(raw)


def _as_utc(value: Optional[datetime]) -> Optional[datetime]:
    if value is None:
        return None
    if value.tzinfo is None:
        local = datetime.now().astimezone().tzinfo
        value = value.replace(tzinfo=local)
    return value.astimezone(timezone.utc)

