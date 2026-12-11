"""Reconcile internal position state with the Alpaca book."""
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Resting sells that protect a long. A market or limit sell is an exit already in flight.
PROTECTIVE_ORDER_TYPES = {"stop", "stop_limit", "trailing_stop"}


def _optional_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, str)):
        try:
            number = float(value)
        except ValueError:
            return None
        if number == number and abs(number) != float("inf"):
            return number
    return None


def _field(order: Any, *names: str) -> str:
    for name in names:
        raw = getattr(order, name, None)
        if raw is None:
            continue
        value = raw.value if hasattr(raw, "value") else raw
        if isinstance(value, str) and value:
            return value.lower()
    return ""


def build_broker_snapshot(positions: Any, orders: Optional[list]) -> dict:
    """Open positions, filled long quantities, pending orders, and active stops.

    ``orders`` is None when the order list could not be read. Filled quantity
    is the long position size. A stop larger than that size can open a short.
    """
    position_symbols = []
    filled_qty = {}
    for pos in positions or []:
        symbol = getattr(pos, "symbol", None)
        if not symbol:
            continue
        position_symbols.append(symbol)
        qty = _optional_float(getattr(pos, "qty", None))
        if qty is not None and qty > 0:
            filled_qty[symbol] = qty

    pending_orders = []
    active_stops = {}
    if orders is not None:
        for order in orders:
            symbol = getattr(order, "symbol", None)
            side = _field(order, "side")
            order_type = _field(order, "type", "order_type")
            qty = _optional_float(getattr(order, "qty", None)) or 0.0
            filled = _optional_float(getattr(order, "filled_qty", None)) or 0.0
            stop_price = _optional_float(getattr(order, "stop_price", None))
            pending_orders.append({
                "symbol": symbol,
                "side": side,
                "order_type": order_type,
                "qty": qty,
                "filled_qty": filled,
                "stop_price": stop_price,
                "order_id": str(getattr(order, "id", "") or ""),
            })
            if side == "sell" and order_type in PROTECTIVE_ORDER_TYPES and symbol:
                remaining = max(qty - filled, 0.0)
                slot = active_stops.setdefault(symbol, {
                    "stop_price": None,
                    "remaining_qty": 0.0,
                    "order_ids": [],
                })
                slot["remaining_qty"] += remaining
                # The loosest resting stop is the price that is actually working.
                if stop_price is not None and (
                    slot["stop_price"] is None or stop_price < slot["stop_price"]
                ):
                    slot["stop_price"] = stop_price
                slot["order_ids"].append(str(getattr(order, "id", "") or ""))

    return {
        "position_symbols": position_symbols,
        "filled_qty": filled_qty,
        "pending_orders": pending_orders,
        "active_stops": active_stops,
        "orders_known": orders is not None,
    }


def apply_broker_reconciliation(order_tracker, positions, orders, orders_known: bool) -> dict:
    """Match the order tracker to Alpaca and return the broker book.

    Tracked symbols follow open positions and pending orders. Filled
    quantities and active stop prices are on the returned snapshot so the
    watchdog can use the broker's stop instead of a tighter internal one.
    """
    snapshot = build_broker_snapshot(positions, orders if orders_known else None)
    alpaca_symbols = set(snapshot["position_symbols"])
    tracked_symbols = set(order_tracker.last_order_time.keys())
    if orders_known:
        working_symbols = {
            order["symbol"] for order in snapshot["pending_orders"] if order.get("symbol")
        }
    else:
        working_symbols = set(tracked_symbols)

    missing_in_alpaca = tracked_symbols - alpaca_symbols - working_symbols
    missing_in_tracker = alpaca_symbols - tracked_symbols

    # Capture the tracking clock before it is cleared. A stop can fill with
    # no exit from this process; the caller uses this time to find that fill.
    closed_positions = {}
    if missing_in_alpaca:
        logger.warning(
            f"⚠️  Tracked positions not in broker: {missing_in_alpaca} "
            f"(May have been manually closed)"
        )
        for symbol in missing_in_alpaca:
            closed_positions[symbol] = order_tracker.last_order_time.get(symbol)
            order_tracker.clear_tracking(symbol)

    if missing_in_tracker:
        logger.warning(
            f"⚠️  Broker positions not tracked: {missing_in_tracker} "
            f"(May have been manually opened)"
        )
        for symbol in missing_in_tracker:
            order_tracker.track_position(symbol)

    if orders_known:
        exiting = {
            order["symbol"]
            for order in snapshot["pending_orders"]
            if order.get("side") == "sell" and order.get("order_type") not in PROTECTIVE_ORDER_TYPES
        }
        for symbol, filled in snapshot["filled_qty"].items():
            if symbol in exiting:
                continue
            stop = snapshot["active_stops"].get(symbol)
            if not stop:
                logger.warning("%s filled qty %s has no resting protective stop", symbol, filled)
                continue
            if abs(stop["remaining_qty"] - filled) > 1e-6:
                logger.warning(
                    "%s protective stop remaining %s at %s does not match filled qty %s",
                    symbol,
                    stop["remaining_qty"],
                    stop["stop_price"],
                    filled,
                )

    snapshot["closed_positions"] = closed_positions
    snapshot["opened_positions"] = sorted(missing_in_tracker)
    return snapshot
