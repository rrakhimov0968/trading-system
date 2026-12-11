"""Paper-path exits stay inside the position, and stops match the Alpaca book.

The original 20-day low, which can include pre-entry prices, remains available
as baseline_rolling_20_day_low_exit for backtests.
"""
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from agents.execution_agent import ExecutionAgent
from config.settings import AlpacaConfig, AppConfig, DatabaseConfig, LogLevel, TradingMode
from core.broker_state import apply_broker_reconciliation
from core.exits import baseline_rolling_20_day_low_exit, post_entry_rolling_low_exit
from core.order_tracker import OrderTracker
from core.position_manager import PositionManager
from models.audit import ExecutionResult
from models.market_data import Bar, MarketData
from models.signal import SignalAction, TradingSignal
from utils.database import DatabaseManager


def _config(**overrides) -> AppConfig:
    base = dict(
        trading_mode=TradingMode.PAPER,
        log_level=LogLevel.INFO,
        alpaca=AlpacaConfig(api_key="k", secret_key="s", paper=True),
        anthropic=None,
        groq=None,
        ollama=None,
        database=DatabaseConfig(url="sqlite:///:memory:"),
        symbols=["AAPL"],
    )
    base.update(overrides)
    return AppConfig(**base)


def _oscillating_bars(post_entry_low=99.0, spike_on=None, spike_low=90.0, n=40):
    """Closes alternate so RSI stays near 50. Lows before the open are 80."""
    start = datetime(2026, 6, 1)
    opened_index = 25
    bars = []
    for i in range(n):
        close = 100.0 if i % 2 == 0 else 100.5
        low = 80.0 if i <= opened_index else post_entry_low
        if spike_on is not None and i == spike_on:
            low = spike_low
        bars.append(Bar(
            timestamp=start + timedelta(days=i),
            open=close,
            high=close + 0.5,
            low=low,
            close=close,
            volume=1_000_000,
            symbol="AAPL",
            timeframe="1Day",
        ))
    return bars, bars[opened_index].timestamp


def _tight_bars(n=40):
    start = datetime(2026, 6, 1)
    bars = []
    for i in range(n):
        bars.append(Bar(
            timestamp=start + timedelta(days=i),
            open=100.0,
            high=100.2,
            low=99.8,
            close=100.0,
            volume=1_000_000,
            symbol="AAPL",
            timeframe="1Day",
        ))
    return bars


def _agent(order_reads, positions):
    agent = ExecutionAgent.__new__(ExecutionAgent)
    agent.client = Mock()
    agent._correlation_id = "test"
    for name in ("log_info", "log_warning", "log_error", "log_debug", "log_exception"):
        setattr(agent, name, lambda *a, **k: None)
    reads = list(order_reads)

    def get_open_orders(symbol=None):
        if len(reads) > 1:
            return reads.pop(0)
        return reads[0]

    agent.get_open_orders = Mock(side_effect=get_open_orders)
    agent.get_positions = Mock(return_value=positions)
    agent._submit_idempotent = Mock(return_value=SimpleNamespace(id="new-stop"))
    return agent


def _stop(qty="4", price=80.0, order_id="stop-1"):
    return SimpleNamespace(
        id=order_id, symbol="AAPL", side="sell", type="stop",
        qty=qty, filled_qty="0", stop_price=price,
    )


def _position(qty="4", price="100", entry="100"):
    return SimpleNamespace(
        symbol="AAPL", qty=qty, qty_available=qty,
        avg_entry_price=entry, current_price=price,
    )


def test_baseline_uses_a_pre_entry_low_and_the_paper_exit_does_not():
    bars, opened_at = _oscillating_bars()
    lows = [bar.low for bar in bars]
    stamps = [bar.timestamp for bar in bars]

    assert baseline_rolling_20_day_low_exit(lows, 100.0) == 80.0
    assert post_entry_rolling_low_exit(lows, stamps, 100.0, opened_at) is None
    assert post_entry_rolling_low_exit(lows, stamps, 100.0, None) is None


def test_paper_exit_sells_a_low_printed_after_the_open():
    bars, opened_at = _oscillating_bars(spike_on=30, spike_low=90.0)
    lows = [bar.low for bar in bars]
    stamps = [bar.timestamp for bar in bars]

    assert post_entry_rolling_low_exit(lows, stamps, 100.0, opened_at) == 90.0

    data = Mock()
    data.process.return_value = {"AAPL": MarketData(symbol="AAPL", bars=bars)}
    execution = Mock()
    execution.get_positions.return_value = [_position()]
    execution.submit_guarded_exit.return_value = {
        "order_id": "exit-1", "status": "new", "filled_qty": 0,
    }
    db = Mock()
    db.get_open_positions_with_strategy.return_value = [{
        "symbol": "AAPL",
        "strategy_name": "MeanReversion",
        "entry_price": 100.0,
        "qty": 4,
        "stop_loss": None,
        "opened_at": opened_at,
    }]
    manager = PositionManager(
        config=_config(), execution_agent=execution, data_agent=data, database_manager=db,
    )

    result = manager.check_stops()

    assert result["symbols_exited"] == []
    execution.submit_guarded_exit.assert_called_once()
    assert execution.submit_guarded_exit.call_args.args[0] == "AAPL"


def test_watchdog_does_not_sell_on_a_pre_entry_low():
    bars, opened_at = _oscillating_bars()
    data = Mock()
    data.process.return_value = {"AAPL": MarketData(symbol="AAPL", bars=bars)}
    execution = Mock()
    execution.get_positions.return_value = [_position()]
    execution.submit_guarded_exit.side_effect = AssertionError("market sell")
    db = Mock()
    db.get_open_positions_with_strategy.return_value = [{
        "symbol": "AAPL",
        "strategy_name": "MeanReversion",
        "stop_loss": None,
        "opened_at": opened_at,
    }]
    manager = PositionManager(
        config=_config(), execution_agent=execution, data_agent=data, database_manager=db,
    )

    result = manager.check_stops()

    assert result["symbols_exited"] == []
    assert result["stop_orders_placed"] == 0
    execution.submit_guarded_exit.assert_not_called()


def test_stop_replacement_covers_the_filled_qty_and_does_not_short():
    position = [SimpleNamespace(symbol="AAPL", qty="4")]
    agent = _agent([[_stop(qty="10", price=95.0)], []], position)

    assert agent.ensure_protective_stop("AAPL", 10, 95) is True

    request = agent._submit_idempotent.call_args.args[0]
    assert request.qty == 4
    assert request.stop_price == 95
    assert request.qty <= 4


def test_a_stop_that_will_not_cancel_does_not_send_a_second_sell(monkeypatch):
    ticks = {"n": 0.0}

    def monotonic():
        ticks["n"] += 10.0
        return ticks["n"]

    monkeypatch.setattr("agents.execution_agent.time.monotonic", monotonic)
    monkeypatch.setattr("agents.execution_agent.time.sleep", lambda *_a, **_k: None)
    stop = _stop(qty="10", price=90.0)
    agent = _agent([[stop]], [SimpleNamespace(symbol="AAPL", qty="4")])
    agent._submit_idempotent.side_effect = AssertionError("second sell")

    assert agent.ensure_protective_stop("AAPL", 4, 99) is False

    agent._submit_idempotent.assert_not_called()
    agent.client.cancel_order_by_id.assert_called_with("stop-1")
    agent.client.submit_order.assert_not_called()


def test_watchdog_keeps_the_broker_stop_when_it_cannot_tighten(monkeypatch):
    ticks = {"n": 0.0}

    def monotonic():
        ticks["n"] += 10.0
        return ticks["n"]

    monkeypatch.setattr("agents.execution_agent.time.monotonic", monotonic)
    monkeypatch.setattr("agents.execution_agent.time.sleep", lambda *_a, **_k: None)
    bars = _tight_bars()
    stop = _stop(qty="4", price=80.0)
    agent = _agent([[stop]], [_position()])
    agent._submit_idempotent.side_effect = AssertionError("second sell")
    agent.process = Mock(side_effect=AssertionError("market sell"))
    data = Mock()
    data.process.return_value = {"AAPL": MarketData(symbol="AAPL", bars=bars)}
    db = Mock()
    db.get_open_positions_with_strategy.return_value = []
    manager = PositionManager(
        config=_config(), execution_agent=agent, data_agent=data, database_manager=db,
    )

    result = manager.check_stops()

    assert result["symbols_exited"] == []
    assert result["stop_orders_placed"] == 0
    agent._submit_idempotent.assert_not_called()
    agent.process.assert_not_called()
    assert any("Broker stop coverage unconfirmed" in err for err in result["errors"])


def test_hard_stop_still_exits_when_the_broker_stop_is_looser(monkeypatch, tmp_path):
    """A price through the watchdog stop still sells. An uncancellable stop does not."""
    ticks = {"n": 0.0}

    def monotonic():
        ticks["n"] += 10.0
        return ticks["n"]

    monkeypatch.setattr("agents.execution_agent.time.monotonic", monotonic)
    monkeypatch.setattr("agents.execution_agent.time.sleep", lambda *_a, **_k: None)
    monkeypatch.setenv("ENTRY_STATE_PATH", str(tmp_path / "intents.sqlite3"))
    stop = _stop(qty="4", price=80.0)
    agent = _agent([[stop]], [_position(price="90", entry="100")])
    agent._submit_idempotent.side_effect = AssertionError("second sell")
    agent.process = Mock(side_effect=AssertionError("market sell"))
    agent.config = _config()
    agent.client.get_clock.return_value.is_open = True
    data = Mock()
    data.process.return_value = {}
    db = Mock()
    db.get_open_positions_with_strategy.return_value = []
    manager = PositionManager(
        config=_config(), execution_agent=agent, data_agent=data, database_manager=db,
    )

    result = manager.check_stops()

    assert result["symbols_exited"] == []
    agent.process.assert_not_called()
    agent._submit_idempotent.assert_not_called()
    agent.client.cancel_order_by_id.assert_called_with("stop-1")
    assert any("Failed to execute stop-loss" in err for err in result["errors"])


def test_watchdog_replaces_a_loose_stop_with_the_filled_quantity():
    bars = _tight_bars()
    stop = _stop(qty="10", price=80.0)
    agent = _agent([[stop], []], [_position()])
    agent.process = Mock(side_effect=AssertionError("market sell"))
    data = Mock()
    data.process.return_value = {"AAPL": MarketData(symbol="AAPL", bars=bars)}
    db = Mock()
    db.get_open_positions_with_strategy.return_value = []
    manager = PositionManager(
        config=_config(), execution_agent=agent, data_agent=data, database_manager=db,
    )
    desired = manager._calculate_stop_price("AAPL", 100.0, 100.0, "Unknown")

    result = manager.check_stops()

    request = agent._submit_idempotent.call_args.args[0]
    assert request.qty == 4
    assert request.stop_price == round(desired, 2)
    assert result["symbols_exited"] == []
    agent.process.assert_not_called()


def test_open_time_stays_on_the_first_fill(tmp_path):
    config = _config(database=DatabaseConfig(url=f"sqlite:///{tmp_path / 'opens.db'}"))
    db = DatabaseManager(config=config)
    first = datetime(2026, 6, 2, 15, 0)
    second = datetime(2026, 6, 4, 15, 0)
    for ts, qty, oid in ((first, 4, "b1"), (second, 2, "b2")):
        signal = TradingSignal(
            symbol="AAPL", action=SignalAction.BUY, strategy_name="MeanReversion",
            confidence=0.8, price=100.0, qty=qty, timestamp=ts,
        )
        result = ExecutionResult(
            signal=signal, order_id=oid, executed=True, fill_price=100.0, execution_time=ts,
        )
        db.log_trade(signal, execution_result=result)

    opened = db.get_open_positions_with_strategy()

    assert opened[0]["opened_at"] == first
    assert opened[0]["qty"] == pytest.approx(6.0)


def test_reconcile_records_filled_qty_pending_orders_and_active_stops(tmp_path):
    tracker = OrderTracker(state_path=str(tmp_path / "tracker.json"), max_orders_per_day=10)
    positions = [SimpleNamespace(symbol="AAPL", qty="4", current_price="100")]
    orders = [
        SimpleNamespace(
            id="s1", symbol="AAPL", side="sell", type="stop",
            qty="10", filled_qty="0", stop_price="90",
        ),
        SimpleNamespace(
            id="b1", symbol="MSFT", side="buy", type="limit",
            qty="1", filled_qty="0", stop_price=None,
        ),
    ]

    snapshot = apply_broker_reconciliation(tracker, positions, orders, True)

    assert snapshot["filled_qty"]["AAPL"] == 4
    assert snapshot["active_stops"]["AAPL"]["stop_price"] == 90
    assert snapshot["active_stops"]["AAPL"]["remaining_qty"] == 10
    assert any(order["symbol"] == "MSFT" and order["side"] == "buy" for order in snapshot["pending_orders"])
    assert "AAPL" in tracker.last_order_time
    assert tracker.daily_order_count == {}


def test_orchestrator_reconcile_stores_the_broker_book(mock_config, tmp_path, monkeypatch):
    monkeypatch.setenv("ORDER_TRACKER_STATE_PATH", str(tmp_path / "tracker.json"))
    with patch("core.orchestrator.ExecutionAgent") as mock_exec:
        agent = mock_exec.return_value
        agent.get_positions.return_value = [
            SimpleNamespace(symbol="AAPL", qty="4", current_price="100"),
        ]
        agent.get_open_orders.return_value = [
            SimpleNamespace(
                id="s1", symbol="AAPL", side="sell", type="stop",
                qty="4", filled_qty="0", stop_price="90",
            ),
        ]
        agent.get_closed_orders.return_value = []
        agent.get_account.return_value = SimpleNamespace(equity="100000")
        from core.orchestrator import TradingSystemOrchestrator

        orchestrator = TradingSystemOrchestrator(config=mock_config)
        orchestrator.reconcile_positions()

    assert orchestrator.broker_state["filled_qty"]["AAPL"] == 4
    assert orchestrator.broker_state["active_stops"]["AAPL"]["stop_price"] == 90
    assert orchestrator.broker_state["active_stops"]["AAPL"]["remaining_qty"] == 4
    assert orchestrator.broker_state["pending_orders"][0]["order_id"] == "s1"
