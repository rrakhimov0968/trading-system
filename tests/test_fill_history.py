"""Broker fills are stored when a position appears or disappears."""
import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

from config.settings import DatabaseConfig
from models.signal import SignalAction
from utils.database import DatabaseManager, TradeHistory

from tests.test_exit_reconciliation import _config


def _db(tmp_path) -> DatabaseManager:
    return DatabaseManager(config=_config(
        database=DatabaseConfig(url=f"sqlite:///{tmp_path / 'fills.db'}"),
    ))


def _rows(db: DatabaseManager):
    with db.session() as session:
        found = session.query(TradeHistory).order_by(TradeHistory.timestamp).all()
        return [
            {
                "symbol": row.symbol,
                "action": row.action,
                "qty": row.qty,
                "fill_price": row.fill_price,
                "order_id": row.order_id,
                "executed": row.executed,
                "timestamp": row.timestamp,
                "execution_time": row.execution_time,
                "stop_loss": row.stop_loss,
            }
            for row in found
        ]


def _stop_book():
    buy = SimpleNamespace(
        id="buy-1", symbol="JPM", side="buy", type="limit",
        filled_qty="3", filled_avg_price="314.73",
        filled_at=datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc),
        stop_price=None, legs=[],
    )
    stop = SimpleNamespace(
        id="stop-1", symbol="JPM", side="sell", type="stop",
        filled_qty="3", filled_avg_price="308.44",
        filled_at=datetime(2026, 12, 8, 15, 39, 55, tzinfo=timezone.utc),
        stop_price="308.48", legs=None,
    )
    expired = SimpleNamespace(
        id="stop-expired", symbol="JPM", side="sell", type="stop",
        filled_qty="0", filled_avg_price=None, filled_at=None,
        stop_price="308.48", legs=[],
    )
    parent = SimpleNamespace(
        id="buy-1", symbol="JPM", side="buy", type="limit",
        filled_qty="3", filled_avg_price="314.73",
        filled_at=datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc),
        stop_price=None, legs=[stop],
    )
    return buy, parent, expired


def test_disappeared_position_records_the_stop_fill_once(tmp_path):
    from core.fill_history import record_broker_fills_for_reconciliation

    db = _db(tmp_path)
    _, parent, expired = _stop_book()
    agent = SimpleNamespace(get_closed_orders=lambda symbol: [parent, expired])
    snapshot = {
        "closed_positions": {
            "JPM": datetime(2026, 12, 8, 9, 34, tzinfo=timezone.utc),
        },
        "opened_positions": [],
    }

    assert record_broker_fills_for_reconciliation(db, agent, snapshot) == 1
    assert record_broker_fills_for_reconciliation(db, agent, snapshot) == 0

    rows = _rows(db)
    assert len(rows) == 1
    assert rows[0]["symbol"] == "JPM"
    assert rows[0]["action"] == SignalAction.SELL
    assert rows[0]["qty"] == 3
    assert rows[0]["fill_price"] == 308.44
    assert rows[0]["order_id"] == "stop-1"
    assert rows[0]["executed"] is True
    # 15:39:55 UTC is 10:39:55 in America/New_York.
    assert rows[0]["timestamp"] == datetime(2026, 12, 8, 10, 39, 55)
    assert rows[0]["execution_time"] == datetime(2026, 12, 8, 10, 39, 55)
    assert rows[0]["stop_loss"] == 308.48


def test_new_position_records_a_recent_buy_and_skips_a_stored_one(tmp_path):
    from core.fill_history import record_broker_fills_for_reconciliation

    db = _db(tmp_path)
    buy, _, _ = _stop_book()
    buy.filled_at = datetime.now(timezone.utc)
    agent = SimpleNamespace(get_closed_orders=lambda symbol: [buy])

    assert record_broker_fills_for_reconciliation(
        db, agent, {"opened_positions": ["JPM"], "closed_positions": {}},
    ) == 1
    assert record_broker_fills_for_reconciliation(
        db, agent, {"opened_positions": ["JPM"], "closed_positions": {}},
    ) == 0
    assert _rows(db)[0]["action"] == SignalAction.BUY
    assert _rows(db)[0]["fill_price"] == 314.73


def test_missing_tracking_clock_records_only_a_recent_sell(tmp_path):
    from core.fill_history import record_broker_fills_for_reconciliation

    db = _db(tmp_path)
    old = SimpleNamespace(
        id="old-sell", symbol="JPM", side="sell", type="market",
        filled_qty="3", filled_avg_price="291.22",
        filled_at=datetime(2026, 3, 10, 15, 47, tzinfo=timezone.utc),
        stop_price=None, legs=[],
    )
    recent = SimpleNamespace(
        id="new-sell", symbol="JPM", side="sell", type="stop",
        filled_qty="3", filled_avg_price="308.44",
        filled_at=datetime.now(timezone.utc),
        stop_price="308.48", legs=[],
    )
    agent = SimpleNamespace(get_closed_orders=lambda symbol: [old, recent])

    assert record_broker_fills_for_reconciliation(
        db, agent, {"closed_positions": {"JPM": None}, "opened_positions": []},
    ) == 1
    assert [row["order_id"] for row in _rows(db)] == ["new-sell"]


def test_broker_read_failure_does_not_raise(tmp_path):
    from core.fill_history import record_broker_fills_for_reconciliation

    def boom(symbol):
        raise RuntimeError("broker down")

    recorded = record_broker_fills_for_reconciliation(
        _db(tmp_path),
        SimpleNamespace(get_closed_orders=boom),
        {"closed_positions": {"JPM": datetime(2026, 12, 8, 9, 34)}, "opened_positions": []},
    )
    assert recorded == 0


def test_reconciliation_reports_the_tracking_clock_before_clearing(tmp_path):
    from core.broker_state import apply_broker_reconciliation
    from core.order_tracker import OrderTracker

    tracker = OrderTracker(state_path=str(tmp_path / "tracker.json"), max_orders_per_day=10)
    tracked_at = datetime(2026, 12, 8, 9, 34)
    tracker.last_order_time["JPM"] = tracked_at

    snapshot = apply_broker_reconciliation(tracker, [], [], orders_known=True)

    assert snapshot["closed_positions"]["JPM"] == tracked_at
    assert "JPM" not in tracker.last_order_time
    assert snapshot["opened_positions"] == []


def test_orchestrator_records_a_stop_when_the_position_disappears(mock_config, tmp_path, monkeypatch):
    monkeypatch.setenv("ORDER_TRACKER_STATE_PATH", str(tmp_path / "tracker.json"))
    _, parent, expired = _stop_book()
    with patch("core.orchestrator.ExecutionAgent") as mock_exec:
        agent = mock_exec.return_value
        agent.get_positions.return_value = []
        agent.get_open_orders.return_value = []
        agent.get_closed_orders.return_value = [parent, expired]
        agent.get_account.return_value = SimpleNamespace(equity="100000")
        from core.orchestrator import TradingSystemOrchestrator

        orchestrator = TradingSystemOrchestrator(config=mock_config)
        orchestrator.order_tracker.last_order_time["JPM"] = datetime(
            2026, 12, 8, 9, 34, tzinfo=timezone.utc,
        )
        orchestrator.reconcile_positions()

    rows = _rows(orchestrator.db_manager)
    assert [row["order_id"] for row in rows] == ["stop-1"]
    assert rows[0]["fill_price"] == 308.44
    assert "JPM" not in orchestrator.order_tracker.last_order_time


def test_async_orchestrator_records_a_stop_when_the_position_disappears(mock_config, tmp_path, monkeypatch):
    monkeypatch.setenv("ORDER_TRACKER_STATE_PATH", str(tmp_path / "tracker.json"))
    _, parent, expired = _stop_book()
    with patch("core.async_orchestrator.ExecutionAgent") as mock_exec:
        agent = mock_exec.return_value
        agent.get_positions.return_value = []
        agent.get_open_orders.return_value = []
        agent.get_closed_orders.return_value = [parent, expired]
        agent.get_account.return_value = SimpleNamespace(equity="100000")
        from core.async_orchestrator import AsyncTradingSystemOrchestrator

        orchestrator = AsyncTradingSystemOrchestrator(config=mock_config)
        orchestrator.order_tracker.last_order_time["JPM"] = datetime(
            2026, 12, 8, 9, 34, tzinfo=timezone.utc,
        )
        asyncio.run(orchestrator.reconcile_positions())

    rows = _rows(orchestrator.db_manager)
    assert [row["order_id"] for row in rows] == ["stop-1"]
