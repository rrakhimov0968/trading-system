"""Offline regression tests for the shared order boundary."""
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from agents.execution_agent import ExecutionAgent
from core.entry_guard import submit_entry
from models.audit import ExecutionResult
from utils.exceptions import ExecutionError


@pytest.fixture
def broker(monkeypatch, tmp_path, mock_config):
    monkeypatch.setenv("ENTRY_STATE_PATH", str(tmp_path / "intents.sqlite3"))
    monkeypatch.setenv("RISK_MAX_GROSS_EXPOSURE", "1.0")
    monkeypatch.chdir(tmp_path)
    return SimpleNamespace(
        config=mock_config,
        client=SimpleNamespace(get_clock=lambda: SimpleNamespace(is_open=True)),
        get_account=lambda: SimpleNamespace(id="paper-account", equity=1000, last_equity=1000, buying_power=100),
        get_positions=lambda: [],
        get_open_orders=lambda: [],
        _order_by_client_id=lambda _: None,
        _order_field=ExecutionAgent._order_field,
    )


def test_unknown_submit_keeps_reservation_across_calls(broker):
    unknown = Mock(side_effect=TimeoutError)
    with pytest.raises(TimeoutError):
        submit_entry(broker, "AAPL", 6, 10, 9.8, unknown, lambda: True)
    submit = Mock()
    with pytest.raises(ExecutionError, match="Unresolved BUY"):
        submit_entry(broker, "AAPL", 6, 10, 9.8, submit, lambda: True)
    with pytest.raises(ExecutionError, match="gross exposure"):
        submit_entry(broker, "MSFT", 6, 10, 9.8, submit, lambda: True)
    submit.assert_not_called()


def test_final_halt_blocks_submission(broker):
    from pathlib import Path

    Path("EMERGENCY_STOP").touch()
    submit = Mock()
    with pytest.raises(ExecutionError, match="halt"):
        submit_entry(broker, "AAPL", 1, 10, 9.8, submit, lambda: True)
    submit.assert_not_called()


def test_acknowledgment_and_partial_fill_are_distinct(execution_agent, sample_trading_signal):
    order = SimpleNamespace(id=uuid4(), status="new", filled_qty="0")
    result = ExecutionResult(signal=sample_trading_signal)
    result.record_submission(execution_agent.order_result(order))
    assert result.order_id == str(order.id)
    assert not result.executed
    assert result.fill_price is None
    order.status = "partially_filled"
    order.filled_qty = "0.5"
    order.filled_avg_price = "12.34"
    result.record_submission(execution_agent.order_result(order))
    assert result.executed
    assert result.filled_qty == 0.5
    assert result.fill_price == 12.34


def test_guarded_entry_submits_bounded_whole_share_order(execution_agent, monkeypatch):
    from alpaca.trading.enums import OrderClass

    agent = execution_agent
    monkeypatch.setattr("agents.execution_agent.is_market_open", lambda: True)
    monkeypatch.setattr(agent, "_reference_price", lambda *args, **kwargs: 100)
    account = SimpleNamespace(id="paper-account", equity=1000, last_equity=1000, buying_power=1000)
    agent.get_account = Mock(return_value=account)
    agent.get_positions = Mock(return_value=[])
    agent.get_open_orders = Mock(return_value=[])
    agent.client.get_clock.return_value.is_open = True

    result = agent.submit_guarded_entry("AAPL", 1, 95, lambda: True)
    request = agent.client.submit_order.call_args.args[0]
    assert request.limit_price == 100
    assert request.stop_loss.stop_price == 95
    assert request.order_class == OrderClass.OTO
    assert result["status"] == "new"
    assert result["filled_qty"] is None


def test_reservations_serialize_competing_entries(broker):
    from concurrent.futures import ThreadPoolExecutor

    accepted = []

    def try_entry(symbol):
        def accept(intent_id):
            accepted.append(intent_id)
            return {"status": "new", "order_id": intent_id}

        try:
            return submit_entry(broker, symbol, 6, 10, 9.8, accept, lambda: True)
        except ExecutionError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(try_entry, ["AAPL", "MSFT"]))
    assert len(accepted) == 1
    assert sum(result is not None for result in results) == 1


def test_log_formatter_redacts_credentials():
    import logging
    from utils.logging import StructuredFormatter

    record = logging.makeLogRecord({
        "msg": "url=postgresql://user:synthetic_password@localhost/db",
        "api_key": "synthetic_api_key",
    })
    result = StructuredFormatter().format(record)
    assert "synthetic_password" not in result
    assert "synthetic_api_key" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [True, False])
async def test_orchestrator_entry_keeps_acknowledgment_unfilled(
    async_mode, monkeypatch, execution_agent, mock_config, sample_trading_signal, tmp_path
):
    from unittest.mock import AsyncMock
    from core import async_orchestrator, orchestrator

    monkeypatch.chdir(tmp_path)
    module = async_orchestrator if async_mode else orchestrator
    scheduler = module.AsyncTradingSystemOrchestrator if async_mode else module.TradingSystemOrchestrator
    monkeypatch.setattr(module, "is_market_open", lambda: True)
    monkeypatch.setattr("agents.execution_agent.is_market_open", lambda: True)
    monkeypatch.setattr(module, "ExecutionAgent", lambda config: execution_agent)
    monkeypatch.setattr(execution_agent, "_reference_price", lambda *args, **kwargs: 100)
    execution_agent.get_account = Mock(return_value=SimpleNamespace(
        id="paper-account", cash=1000, equity=1000, last_equity=1000, buying_power=1000,
    ))
    execution_agent.get_positions = Mock(return_value=[])
    execution_agent.get_open_orders = Mock(return_value=[])
    execution_agent.client.get_clock.return_value.is_open = True

    order = execution_agent.client.submit_order.return_value
    order.status = "new"
    order.filled_qty = "0"
    order.filled_avg_price = None

    mock_config.symbols = ["AAPL"]
    system = scheduler(config=mock_config)
    sample_trading_signal.qty = 1
    sample_trading_signal.stop_loss = 95
    sample_trading_signal.approved = True
    data = {"AAPL": SimpleNamespace(bars=[])}
    system.data_agent.process = Mock(return_value=data)
    system.data_agent.process_async = AsyncMock(return_value=data)
    system.strategy_agent.process = Mock(return_value=[sample_trading_signal])
    system.quant_agent.process = Mock(return_value=[sample_trading_signal])
    system.risk_agent.process = Mock(return_value=[sample_trading_signal])
    system.audit_agent.process = Mock(return_value=SimpleNamespace(summary="Offline test"))

    if async_mode:
        await system.run_async_pipeline(["AAPL"])
    else:
        system._run_iteration()
    summary, outcomes = system.audit_agent.process.call_args.args
    assert summary.signals_executed == 0
    assert len(outcomes) == 1
    assert outcomes[0].order_id == "test_order_123"
    assert outcomes[0].filled_qty == 0
    assert not outcomes[0].executed
    execution_agent.client.submit_order.assert_called_once()
    # The acknowledgment must not start the cooldown or spend the daily cap.
    assert sum(system.order_tracker.daily_order_count.values()) == 0
    assert sample_trading_signal.symbol not in system.order_tracker.last_order_time
    assert system.order_tracker.can_place_order(sample_trading_signal.symbol) == (True, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [True, False])
async def test_orchestrator_records_a_filled_buy(
    async_mode, monkeypatch, execution_agent, mock_config, sample_trading_signal, tmp_path
):
    """A fill with quantity and price consumes one daily slot and the cooldown."""
    from unittest.mock import AsyncMock
    from core import async_orchestrator, orchestrator

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MAX_ORDERS_PER_DAY", "1")
    module = async_orchestrator if async_mode else orchestrator
    scheduler = module.AsyncTradingSystemOrchestrator if async_mode else module.TradingSystemOrchestrator
    monkeypatch.setattr(module, "is_market_open", lambda: True)
    monkeypatch.setattr("agents.execution_agent.is_market_open", lambda: True)
    monkeypatch.setattr(module, "ExecutionAgent", lambda config: execution_agent)
    monkeypatch.setattr(execution_agent, "_reference_price", lambda *args, **kwargs: 100)
    execution_agent.get_account = Mock(return_value=SimpleNamespace(
        id="paper-account", cash=1000, equity=1000, last_equity=1000, buying_power=1000,
    ))
    execution_agent.get_positions = Mock(return_value=[])
    execution_agent.get_open_orders = Mock(return_value=[])
    execution_agent.client.get_clock.return_value.is_open = True
    order = execution_agent.client.submit_order.return_value
    order.status = "filled"
    order.filled_qty = "1"
    order.filled_avg_price = "100.50"

    mock_config.symbols = ["AAPL"]
    system = scheduler(config=mock_config)
    sample_trading_signal.symbol = "AAPL"
    sample_trading_signal.qty = 1
    sample_trading_signal.stop_loss = 95
    sample_trading_signal.approved = True
    data = {"AAPL": SimpleNamespace(bars=[])}
    system.data_agent.process = Mock(return_value=data)
    system.data_agent.process_async = AsyncMock(return_value=data)
    system.strategy_agent.process = Mock(return_value=[sample_trading_signal])
    system.quant_agent.process = Mock(return_value=[sample_trading_signal])
    system.risk_agent.process = Mock(return_value=[sample_trading_signal])
    system.audit_agent.process = Mock(return_value=SimpleNamespace(summary="Offline test"))

    if async_mode:
        await system.run_async_pipeline(["AAPL"])
    else:
        system._run_iteration()

    summary, outcomes = system.audit_agent.process.call_args.args
    assert summary.signals_executed == 1
    assert outcomes[0].executed
    assert outcomes[0].filled_qty == 1
    assert outcomes[0].fill_price == 100.50
    assert sum(system.order_tracker.daily_order_count.values()) == 1
    allowed, reason = system.order_tracker.can_place_order("MSFT")
    assert allowed is False and "Daily order limit" in reason


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [True, False])
@pytest.mark.parametrize("status", ["rejected", "expired"])
async def test_orchestrator_ignores_terminal_unfilled_limits(
    async_mode, status, monkeypatch, execution_agent, mock_config, sample_trading_signal, tmp_path
):
    """A rejected or expired limit does not start the cooldown or spend the daily cap."""
    from unittest.mock import AsyncMock
    from core import async_orchestrator, orchestrator

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MAX_ORDERS_PER_DAY", "1")
    module = async_orchestrator if async_mode else orchestrator
    scheduler = module.AsyncTradingSystemOrchestrator if async_mode else module.TradingSystemOrchestrator
    monkeypatch.setattr(module, "is_market_open", lambda: True)
    monkeypatch.setattr("agents.execution_agent.is_market_open", lambda: True)
    monkeypatch.setattr(module, "ExecutionAgent", lambda config: execution_agent)
    monkeypatch.setattr(execution_agent, "_reference_price", lambda *args, **kwargs: 100)
    execution_agent.get_account = Mock(return_value=SimpleNamespace(
        id="paper-account", cash=1000, equity=1000, last_equity=1000, buying_power=1000,
    ))
    execution_agent.get_positions = Mock(return_value=[])
    execution_agent.get_open_orders = Mock(return_value=[])
    execution_agent.client.get_clock.return_value.is_open = True
    order = execution_agent.client.submit_order.return_value
    order.status = status
    order.filled_qty = "0"
    order.filled_avg_price = None

    mock_config.symbols = ["AAPL"]
    system = scheduler(config=mock_config)
    sample_trading_signal.qty = 1
    sample_trading_signal.stop_loss = 95
    sample_trading_signal.approved = True
    data = {"AAPL": SimpleNamespace(bars=[])}
    system.data_agent.process = Mock(return_value=data)
    system.data_agent.process_async = AsyncMock(return_value=data)
    system.strategy_agent.process = Mock(return_value=[sample_trading_signal])
    system.quant_agent.process = Mock(return_value=[sample_trading_signal])
    system.risk_agent.process = Mock(return_value=[sample_trading_signal])
    system.audit_agent.process = Mock(return_value=SimpleNamespace(summary="Offline test"))

    if async_mode:
        await system.run_async_pipeline(["AAPL"])
    else:
        system._run_iteration()

    _, outcomes = system.audit_agent.process.call_args.args
    assert not outcomes[0].executed
    assert outcomes[0].error
    assert sum(system.order_tracker.daily_order_count.values()) == 0
    assert system.order_tracker.can_place_order(sample_trading_signal.symbol) == (True, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [True, False])
async def test_working_buy_still_blocks_a_second_entry(
    async_mode, monkeypatch, execution_agent, mock_config, sample_trading_signal, tmp_path
):
    """An open day limit blocks a duplicate through the entry guard, not the daily cap."""
    from copy import copy
    from unittest.mock import AsyncMock
    from core import async_orchestrator, orchestrator

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MAX_ORDERS_PER_DAY", "1")
    module = async_orchestrator if async_mode else orchestrator
    scheduler = module.AsyncTradingSystemOrchestrator if async_mode else module.TradingSystemOrchestrator
    monkeypatch.setattr(module, "is_market_open", lambda: True)
    monkeypatch.setattr("agents.execution_agent.is_market_open", lambda: True)
    monkeypatch.setattr(module, "ExecutionAgent", lambda config: execution_agent)
    monkeypatch.setattr(execution_agent, "_reference_price", lambda *args, **kwargs: 100)
    execution_agent.get_account = Mock(return_value=SimpleNamespace(
        id="paper-account", cash=1000, equity=1000, last_equity=1000, buying_power=1000,
    ))
    execution_agent.get_positions = Mock(return_value=[])
    execution_agent.client.get_clock.return_value.is_open = True
    order = execution_agent.client.submit_order.return_value
    order.status = "new"
    order.filled_qty = "0"
    order.filled_avg_price = None
    submitted = {"done": False}

    def submit(request):
        submitted["done"] = True
        return order

    def open_orders(symbol=None):
        if not submitted["done"]:
            return []
        return [SimpleNamespace(symbol=sample_trading_signal.symbol, side="buy")]

    execution_agent.client.submit_order.side_effect = submit
    execution_agent.get_open_orders = Mock(side_effect=open_orders)

    mock_config.symbols = ["AAPL"]
    system = scheduler(config=mock_config)
    sample_trading_signal.qty = 1
    sample_trading_signal.stop_loss = 95
    sample_trading_signal.approved = True
    second = copy(sample_trading_signal)
    data = {"AAPL": SimpleNamespace(bars=[])}
    system.data_agent.process = Mock(return_value=data)
    system.data_agent.process_async = AsyncMock(return_value=data)
    system.strategy_agent.process = Mock(return_value=[sample_trading_signal, second])
    system.quant_agent.process = Mock(return_value=[sample_trading_signal, second])
    system.risk_agent.process = Mock(return_value=[sample_trading_signal, second])
    system.audit_agent.process = Mock(return_value=SimpleNamespace(summary="Offline test"))

    if async_mode:
        await system.run_async_pipeline(["AAPL"])
    else:
        system._run_iteration()

    _, outcomes = system.audit_agent.process.call_args.args
    assert len(outcomes) == 2
    assert not outcomes[0].executed
    assert "working BUY" in (outcomes[1].error or "")
    assert execution_agent.client.submit_order.call_count == 1
    assert sum(system.order_tracker.daily_order_count.values()) == 0
    assert system.order_tracker.can_place_order(sample_trading_signal.symbol) == (True, None)


def test_reconcile_canceled_partial_order_uses_only_confirmed_fill(
    mock_config, execution_agent, sample_trading_signal
):
    from utils.database import DatabaseManager, TradeHistory

    db = DatabaseManager(config=mock_config)
    result = ExecutionResult(signal=sample_trading_signal)
    result.record_submission({"order_id": "ack", "status": "new"})
    db.log_trade(sample_trading_signal, execution_result=result)
    with db.session() as session:
        stored = session.query(TradeHistory).filter_by(order_id="ack").one()
        assert not stored.executed
        assert stored.qty is None
        assert stored.fill_price is None

    execution_agent.client.get_order_by_id.return_value = SimpleNamespace(
        id="ack", status="canceled", filled_qty="0.5", filled_avg_price="101.25"
    )
    db.reconcile_order_fills(execution_agent)
    with db.session() as session:
        stored = session.query(TradeHistory).filter_by(order_id="ack").one()
        assert stored.executed
        assert stored.qty == 0.5
        assert stored.fill_price == 101.25


@pytest.mark.parametrize("scenario, reason", [
    ("wrong_account", "does not match"),
    ("closed_session", "closed session"),
    ("loss_limit", "daily equity loss"),
    ("truncated_snapshot", "truncated"),
    ("working_entry", "gross exposure"),
    ("tier_capacity", "TIER3 exposure"),
    ("max_quantity", "per-position"),
    ("stop_budget", "stop-based risk"),
])
def test_final_guard_rejects_unsafe_entries(broker, monkeypatch, scenario, reason):
    quantity, price, stop = 6, 10, 9.8
    if scenario == "wrong_account":
        monkeypatch.setenv("EXPECTED_BROKER_ACCOUNT_ID", "different-account")
    elif scenario == "closed_session":
        broker.client.get_clock = lambda: SimpleNamespace(is_open=False)
    elif scenario == "loss_limit":
        broker.get_account = lambda: SimpleNamespace(
            id="paper-account", equity=950, last_equity=1000, buying_power=100
        )
    elif scenario == "truncated_snapshot":
        broker.get_open_orders = lambda: [SimpleNamespace(side="sell")] * 200
    elif scenario == "working_entry":
        broker.get_open_orders = lambda: [SimpleNamespace(symbol="MSFT", side="buy", qty=5, limit_price=10)]
    elif scenario == "tier_capacity":
        broker.config.enable_tiered_allocation = True
        broker.get_positions = lambda: [SimpleNamespace(symbol="MSFT", market_value=260)]
    elif scenario == "max_quantity":
        broker.config.risk_max_qty = 5
    elif scenario == "stop_budget":
        stop = 5
    submit = Mock()
    with pytest.raises(ExecutionError, match=reason):
        submit_entry(broker, "AAPL", quantity, price, stop, submit, lambda: True)
    submit.assert_not_called()


def test_definite_rejection_releases_entry_reservation(broker):
    from core.entry_guard import DefiniteOrderRejection

    reject = Mock(side_effect=DefiniteOrderRejection("rejected"))
    with pytest.raises(DefiniteOrderRejection):
        submit_entry(broker, "AAPL", 6, 10, 9.8, reject, lambda: True)
    accept = Mock(return_value={"status": "new"})
    submit_entry(broker, "AAPL", 6, 10, 9.8, accept, lambda: True)
    assert reject.call_args.args[0] != accept.call_args.args[0]


def test_late_entry_halt_releases_reservation(broker):
    reject = Mock()
    with pytest.raises(ExecutionError, match="entry halt"):
        submit_entry(broker, "AAPL", 6, 10, 9.8, reject, lambda: False)
    reject.assert_not_called()
    accept = Mock(return_value={"status": "new"})
    submit_entry(broker, "AAPL", 6, 10, 9.8, accept, lambda: True)
    accept.assert_called_once()


@pytest.mark.asyncio
async def test_equity_halt_keeps_async_watchdog_and_reconciliation_running(monkeypatch, mock_config):
    from unittest.mock import AsyncMock
    from core import async_orchestrator

    system = async_orchestrator.AsyncTradingSystemOrchestrator.__new__(
        async_orchestrator.AsyncTradingSystemOrchestrator
    )
    mock_config.symbols = ["AAPL"]
    system.config = mock_config
    system._health_check_all = AsyncMock(return_value=True)
    system.position_manager = Mock()
    system.position_manager.check_stops.return_value = {}
    system.execution_agent = Mock()
    system.execution_agent.get_account.return_value = SimpleNamespace(equity=800)
    system.circuit_breaker = Mock()
    system.circuit_breaker.is_open.return_value = True
    system.run_async_pipeline = AsyncMock()
    system.reconcile_positions = AsyncMock(side_effect=lambda: setattr(system, "running", False))
    monkeypatch.setattr(async_orchestrator, "is_market_open", lambda: True)
    monkeypatch.setattr(async_orchestrator.asyncio, "sleep", AsyncMock())
    # Keep pytest's event-loop signal handlers intact.
    monkeypatch.setattr(async_orchestrator.asyncio.get_running_loop(), "add_signal_handler", Mock())

    await system.start()

    system.position_manager.check_stops.assert_called_once()
    system.circuit_breaker.check_equity_drop.assert_called_once_with(800)
    system.execution_agent.cancel_managed_entries.assert_called_once()
    system.reconcile_positions.assert_awaited_once()
    system.run_async_pipeline.assert_not_awaited()


@pytest.mark.parametrize("order_type, quantity, filled, stop, protected", [
    ("market", 5, 0, 95, False),
    ("stop", 5, 1, 95, False),
    ("stop", 5, 0, 94, False),
    ("stop", 5, 0, 95, True),
])
def test_working_sell_counts_as_protection_only_with_stop_coverage(
    execution_agent, order_type, quantity, filled, stop, protected, monkeypatch
):
    ticks = {"n": 0.0}

    def monotonic():
        ticks["n"] += 10.0
        return ticks["n"]

    monkeypatch.setattr("agents.execution_agent.time.monotonic", monotonic)
    monkeypatch.setattr("agents.execution_agent.time.sleep", lambda *_a, **_k: None)
    execution_agent.get_positions = Mock(return_value=[SimpleNamespace(symbol="AAPL", qty="5")])
    execution_agent.get_open_orders = Mock(return_value=[
        SimpleNamespace(side="sell", type=order_type, qty=quantity, filled_qty=filled, stop_price=stop, id="ord-1")
    ])
    assert execution_agent.ensure_protective_stop("AAPL", 5, 95) is protected
    execution_agent.client.submit_order.assert_not_called()


def test_ambiguous_exit_blocks_retry_until_broker_confirms_terminal_state(execution_agent):
    agent = execution_agent
    agent.client.get_clock.return_value.is_open = True
    agent.get_open_orders = Mock(return_value=[])
    agent.release_for_exit = Mock(return_value=1.25)
    agent.process = Mock(side_effect=TimeoutError("response lost"))
    with pytest.raises(TimeoutError):
        agent.submit_guarded_exit("AAPL", 1.5)
    original_request = agent.process.call_args.args[0]
    agent._order_by_client_id = Mock(return_value=None)
    with pytest.raises(ExecutionError, match="Unresolved exit intent"):
        agent.submit_guarded_exit("AAPL", 1.5)
    agent.process.assert_called_once()
    agent._order_by_client_id.assert_called_once_with(original_request["client_order_id"])
    agent._order_by_client_id.return_value = SimpleNamespace(status="filled")
    agent.process.side_effect = None
    agent.process.return_value = {"order_id": "new exit", "status": "new", "filled_qty": 0}
    agent.submit_guarded_exit("AAPL", 1.5)
    next_request = agent.process.call_args.args[0]
    assert next_request["quantity"] == 1.25
    assert next_request["client_order_id"] != original_request["client_order_id"]


@pytest.mark.parametrize("status", ["new", "accepted"])
def test_working_exit_is_not_sold_again(execution_agent, status):
    agent = execution_agent
    agent.client.get_clock.return_value.is_open = True
    agent.get_open_orders = Mock(return_value=[])
    agent.release_for_exit = Mock(return_value=5.0)
    agent.process = Mock(return_value={"order_id": "exit-1", "status": status, "filled_qty": 0})

    assert agent.submit_guarded_exit("AAPL", 5)["status"] == status

    agent._order_by_client_id = Mock(return_value=SimpleNamespace(id="exit-1", status=status))
    with pytest.raises(ExecutionError, match="Unresolved exit intent"):
        agent.submit_guarded_exit("AAPL", 5)
    agent.process.assert_called_once()


def test_a_stop_that_will_not_cancel_blocks_the_market_sell(execution_agent, monkeypatch):
    ticks = {"n": 0.0}

    def monotonic():
        ticks["n"] += 10.0
        return ticks["n"]

    monkeypatch.setattr("agents.execution_agent.time.monotonic", monotonic)
    monkeypatch.setattr("agents.execution_agent.time.sleep", lambda *_a, **_k: None)
    agent = execution_agent
    agent.client.get_clock.return_value.is_open = True
    stop = SimpleNamespace(id="stop-1", side="sell", type="stop", stop_price=95, symbol="AAPL")
    agent.get_open_orders = Mock(return_value=[stop])
    agent.process = Mock(side_effect=AssertionError("market sell"))

    with pytest.raises(ExecutionError, match="Cannot establish sellable quantity"):
        agent.submit_guarded_exit("AAPL", 5)
    with pytest.raises(ExecutionError, match="Cannot establish sellable quantity"):
        agent.submit_guarded_exit("AAPL", 5)

    agent.process.assert_not_called()
    agent.client.cancel_order_by_id.assert_called_with("stop-1")
    agent.client.submit_order.assert_not_called()
    assert agent.get_open_orders("AAPL") == [stop]


def test_rejected_exit_restores_released_stop(execution_agent):
    from core.entry_guard import DefiniteOrderRejection

    agent = execution_agent
    agent.client.get_clock.return_value.is_open = True
    agent.get_open_orders = Mock(return_value=[SimpleNamespace(side="sell", type="stop", stop_price=95)])
    agent.release_for_exit = Mock(return_value=1.25)
    agent.process = Mock(side_effect=DefiniteOrderRejection("rejected"))
    agent.ensure_protective_stop = Mock(return_value=True)
    assert agent.submit_guarded_exit("AAPL", 1.5)["status"] == "rejected"
    agent.ensure_protective_stop.assert_called_once_with("AAPL", 1.25, 95)


def test_halt_cancels_only_managed_buy_orders(execution_agent):
    execution_agent.get_open_orders = Mock(return_value=[
        SimpleNamespace(id="entry", side="buy", client_order_id="entry-123"),
        SimpleNamespace(id="protective", side="sell", client_order_id="entry-456"),
        SimpleNamespace(id="manual", side="buy", client_order_id="manual-789"),
    ])
    execution_agent.cancel_managed_entries()
    execution_agent.client.cancel_order_by_id.assert_called_once_with("entry")


def test_stale_execution_quote_blocks_order(execution_agent):
    from datetime import datetime, timedelta, timezone

    quote = SimpleNamespace(
        ask_price=100, timestamp=datetime.now(timezone.utc) - timedelta(minutes=5)
    )
    execution_agent._market_data_client = Mock()
    execution_agent._market_data_client.get_stock_latest_quote.return_value = {"AAPL": quote}
    with pytest.raises(ExecutionError, match="accepted age window"):
        execution_agent.submit_guarded_entry("AAPL", 1, 95, lambda: True)
    execution_agent.client.submit_order.assert_not_called()


def test_scanner_validation_uses_executable_quote(execution_agent, monkeypatch):
    from datetime import datetime, timezone

    execution_agent.config.use_scanner = True
    monkeypatch.setattr(execution_agent, "_reference_price", Mock(return_value=110))
    scanner = {"scan_prices": {"AAPL": 100}, "scan_timestamp": datetime.now(timezone.utc).isoformat()}
    with pytest.raises(ExecutionError, match="Price gap too large"):
        execution_agent.submit_guarded_entry("AAPL", 1, 95, lambda: True, scanner_data=scanner)
    execution_agent.client.submit_order.assert_not_called()


@pytest.mark.parametrize("configured_timeout, expected", [(None, (5, 10)), ((1, 2), (1, 2))])
def test_broker_transport_has_default_deadlines(monkeypatch, configured_timeout, expected):
    from requests.adapters import HTTPAdapter

    from agents.execution_agent import BrokerHTTPAdapter

    send = Mock()
    monkeypatch.setattr(HTTPAdapter, "send", send)
    request = object()
    BrokerHTTPAdapter().send(request, timeout=configured_timeout)
    send.assert_called_once_with(request, timeout=expected)


def test_fractional_entry_requires_symbol_fractionability(execution_agent):
    execution_agent.config.enable_fractional_shares = True
    execution_agent.client.get_asset.return_value = SimpleNamespace(fractionable=False)
    with pytest.raises(ExecutionError, match="Fractional entry not confirmed"):
        execution_agent.submit_guarded_entry("AAPL", 0.5, 95, lambda: True)
    execution_agent.client.submit_order.assert_not_called()
