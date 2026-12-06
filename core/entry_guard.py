"""Account-scoped entry reservations for a single shared state directory."""
import fcntl
import math
import os
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path

from core.orchestrator_integration import load_symbol_tier_mapping
from utils.exceptions import ExecutionError


class DefiniteOrderRejection(ExecutionError):
    """The broker rejected the first submission before any ambiguous retry."""


TERMINAL_WITHOUT_FILL = {"canceled", "expired", "rejected", "replaced"}


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ExecutionError("Expected a finite positive broker value")
    return number


def submit_entry(agent, symbol, quantity, limit_price, stop_price, submit, entry_allowed):
    """Serialize check and submission across processes sharing the state directory."""
    path = Path(os.getenv("ENTRY_STATE_PATH", "state/entry_intents.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock, closing(sqlite3.connect(path)) as db:
        fcntl.flock(lock, fcntl.LOCK_EX)
        db.execute("""
            CREATE TABLE IF NOT EXISTS intents (
                id TEXT PRIMARY KEY, account TEXT NOT NULL, symbol TEXT NOT NULL,
                notional REAL NOT NULL
            )
        """)
        account = agent.get_account()
        if not getattr(account, "id", None):
            raise ExecutionError("Broker account identity is missing")
        identity = str(account.id)
        expected_id = os.getenv("EXPECTED_BROKER_ACCOUNT_ID")
        if not agent.config.alpaca.paper and not expected_id:
            raise ExecutionError("Live entries require EXPECTED_BROKER_ACCOUNT_ID")
        if expected_id and identity != expected_id:
            raise ExecutionError("Broker account does not match configured identity")
        if not agent.client.get_clock().is_open:
            raise ExecutionError("Broker clock reports a closed session")
        equity = positive(account.equity)
        buying_power = positive(account.buying_power)
        session_reference = positive(account.last_equity)
        if (session_reference - equity) / session_reference >= agent.config.risk_max_daily_loss:
            raise ExecutionError("Broker-referenced daily equity loss limit reached")
        positions = list(agent.get_positions())
        orders = agent.get_open_orders()
        if len(orders) >= 200:
            raise ExecutionError("Open-order snapshot may be truncated")
        live_symbols = {p.symbol for p in positions}
        buys = [o for o in orders if agent._order_field(o, "side") == "buy"]
        if symbol in live_symbols or any(o.symbol == symbol for o in buys):
            raise ExecutionError(f"Position or working BUY already exists for {symbol}")
        reserved = 0.0
        reserved_ids = set()
        pending_values = []
        for intent_id, pending_symbol, notional in db.execute(
            "SELECT id, symbol, notional FROM intents WHERE account = ?", (identity,)
        ).fetchall():
            order = agent._order_by_client_id(intent_id)
            status = agent._order_field(order, "status")
            filled_qty = float(getattr(order, "filled_qty", None) or 0)
            if status in TERMINAL_WITHOUT_FILL and filled_qty == 0:
                db.execute("DELETE FROM intents WHERE id = ?", (intent_id,))
                continue
            if status == "filled" or (status in TERMINAL_WITHOUT_FILL and filled_qty > 0):
                if pending_symbol in live_symbols:
                    db.execute("DELETE FROM intents WHERE id = ?", (intent_id,))
                    continue
            if pending_symbol == symbol:
                raise ExecutionError(f"Unresolved BUY intent for {symbol}")
            reserved += notional
            pending_values.append((pending_symbol, notional))
            reserved_ids.add(intent_id)
        db.commit()
        for order in buys:
            if getattr(order, "client_order_id", None) in reserved_ids:
                continue
            notional = getattr(order, "notional", None)
            if notional is None:
                notional = positive(order.qty) * positive(order.limit_price)
            reserved += positive(notional)
            pending_values.append((order.symbol, positive(notional)))
        exposure = sum(abs(float(position.market_value)) for position in positions)
        if not math.isfinite(exposure):
            raise ExecutionError("Non-finite position exposure")
        quantity, limit_price, stop_price = map(positive, (quantity, limit_price, stop_price))
        notional = quantity * limit_price
        max_gross = positive(os.getenv("RISK_MAX_GROSS_EXPOSURE", "1.0"))
        if notional + reserved > buying_power or exposure + reserved + notional > equity * max_gross:
            raise ExecutionError("BUY would exceed buying power or gross exposure")
        if quantity > agent.config.risk_max_qty or notional > equity * 0.20:
            raise ExecutionError("BUY would exceed per-position limits")
        if agent.config.enable_tiered_allocation:
            mapping = load_symbol_tier_mapping(agent.config)
            tier = mapping.get(symbol, "TIER3")
            allocation = {
                "TIER1": agent.config.tier1_allocation,
                "TIER2": agent.config.tier2_allocation,
                "TIER3": agent.config.tier3_allocation,
            }[tier]
            held = sum(abs(float(p.market_value)) for p in positions if mapping.get(p.symbol, "TIER3") == tier)
            pending = sum(value for name, value in pending_values if mapping.get(name, "TIER3") == tier)
            if held + pending + notional > equity * allocation:
                raise ExecutionError(f"BUY would exceed {tier} exposure")
        if stop_price >= limit_price or quantity * (limit_price - stop_price) > equity * agent.config.risk_max_per_trade:
            raise ExecutionError("Final BUY would exceed its stop-based risk budget")
        intent_id = "entry-" + uuid.uuid4().hex
        db.execute("INSERT INTO intents VALUES (?, ?, ?, ?)", (intent_id, identity, symbol, notional))
        db.commit()
        # Recheck after all broker reads and after making the reservation durable.
        if Path("EMERGENCY_STOP").exists() or not entry_allowed():
            db.execute("DELETE FROM intents WHERE id = ?", (intent_id,))
            db.commit()
            raise ExecutionError("Emergency entry halt is active")
        try:
            result = submit(intent_id)
        except DefiniteOrderRejection:
            db.execute("DELETE FROM intents WHERE id = ?", (intent_id,))
            db.commit()
            raise
        if result.get("status") in TERMINAL_WITHOUT_FILL and not result.get("filled_qty"):
            db.execute("DELETE FROM intents WHERE id = ?", (intent_id,))
            db.commit()
        return result
