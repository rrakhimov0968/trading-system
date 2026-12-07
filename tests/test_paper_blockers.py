"""Regression tests for the four issues that stopped a paper session from running.

1. An unusable audit LLM ended the process at startup.
2. Friday's daily bar was rejected as stale every Monday and after holidays.
3. Reconciling existing broker positions used up the daily order cap.
4. A resting protective stop made every later exit a silent no-op.
"""
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import pytz

from agents.audit_agent import AuditAgent
from agents.data_agent import DataAgent, alpaca_fetch_bounds, alpaca_request_window
from agents.execution_agent import ExecutionAgent
from agents.risk_agent import RiskAgent
from config.settings import AlpacaConfig, AppConfig, DatabaseConfig, LLMConfig, LogLevel, TradingMode
from core import market_hours
from core.equity_log import record_equity
from core.order_tracker import OrderTracker
from core.position_manager import PositionManager
from models.market_data import Bar, MarketData
from models.signal import SignalAction, TradingSignal
from utils.exceptions import RiskCheckError

ET = pytz.timezone("US/Eastern")


def _config(**overrides) -> AppConfig:
    base = dict(
        trading_mode=TradingMode.PAPER,
        log_level=LogLevel.INFO,
        alpaca=AlpacaConfig(api_key="k", secret_key="s", paper=True),
        anthropic=None,
        groq=None,
        ollama=None,
        database=DatabaseConfig(url="sqlite:///:memory:"),
        symbols=["AAPL", "MSFT"],
    )
    base.update(overrides)
    return AppConfig(**base)


# --- 1. Startup -----------------------------------------------------------

@patch("anthropic.Anthropic")
def test_unusable_audit_llm_does_not_fail_the_health_check(mock_anthropic):
    client = Mock()
    client.messages.create.side_effect = Exception("credit balance is too low")
    mock_anthropic.return_value = client

    agent = AuditAgent(config=_config(anthropic=LLMConfig(provider="anthropic", api_key="x", model="m")))
    assert agent.llm_provider == "anthropic"

    health = agent.health_check()

    assert health["status"] == "healthy"
    assert health["llm_accessible"] is False
    assert health["deterministic_mode"] is True
    # The failed provider is dropped so later iterations do not keep calling it.
    assert agent.llm_provider == "none"
    assert agent.health_check()["status"] == "healthy"
    assert client.messages.create.call_count == 1


# --- 2. Daily staleness ---------------------------------------------------

def _daily_series(last_session: datetime, n: int = 30) -> MarketData:
    """Daily bars stamped the way Alpaca stamps them: midnight Eastern."""
    bars = []
    day = last_session
    while len(bars) < n:
        if day.weekday() < 5:
            stamp = ET.localize(datetime(day.year, day.month, day.day)).astimezone(pytz.UTC)
            bars.append(Bar(timestamp=stamp, open=100.0, high=101.0, low=99.0, close=100.0,
                            volume=1_000_000, symbol="AAPL", timeframe="1Day"))
        day -= timedelta(days=1)
    return MarketData(symbol="AAPL", bars=bars[::-1])


def _validate_at(now_et: datetime, data: MarketData) -> bool:
    """Run the validator with the wall clock pinned to `now_et`."""
    import agents.data_agent as data_agent_module

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now_et.astimezone(tz) if tz else now_et.replace(tzinfo=None)

    stub = SimpleNamespace(log_warning=lambda *a, **k: None, log_debug=lambda *a, **k: None)
    with patch.object(data_agent_module, "datetime", FrozenDatetime), \
            patch.object(market_hours, "datetime", FrozenDatetime):
        return DataAgent._validate_market_data(stub, data, "AAPL")


@pytest.mark.parametrize(
    "now_et, last_session, expected",
    [
        # Monday morning: Friday is the last completed session.
        (datetime(2026, 12, 7, 9, 45), datetime(2026, 12, 4), True),
        # Monday morning with a series that stops on Thursday is a real gap.
        (datetime(2026, 12, 7, 9, 45), datetime(2026, 12, 3), False),
        # Ordinary Tuesday.
        (datetime(2026, 12, 8, 9, 45), datetime(2026, 12, 7), True),
        (datetime(2026, 12, 8, 9, 45), datetime(2026, 12, 4), False),
        # Monday after Christmas (Friday 25 Dec 2026 is a holiday).
        (datetime(2026, 12, 28, 9, 45), datetime(2026, 12, 24), True),
        (datetime(2026, 12, 28, 9, 45), datetime(2026, 12, 23), False),
        # Late in the session the previous day's bar is still the newest complete one.
        (datetime(2026, 12, 8, 15, 55), datetime(2026, 12, 7), True),
    ],
)
def test_daily_staleness_follows_the_trading_calendar(now_et, last_session, expected):
    assert _validate_at(ET.localize(now_et), _daily_series(last_session)) is expected


def test_previous_trading_day_skips_weekends_and_holidays():
    assert market_hours.previous_trading_day(datetime(2026, 12, 7).date()) == datetime(2026, 12, 4).date()
    assert market_hours.previous_trading_day(datetime(2026, 12, 28).date()) == datetime(2026, 12, 24).date()
    assert market_hours.previous_trading_day(datetime(2026, 12, 9).date()) == datetime(2026, 12, 8).date()


# --- 3. Daily order cap ---------------------------------------------------

def test_reconciled_positions_do_not_use_the_daily_order_cap(tmp_path):
    tracker = OrderTracker(cooldown_minutes=1440, max_orders_per_day=10,
                           state_path=str(tmp_path / "order_tracker.json"))
    held = ["DIA", "GOOGL", "HD", "IWM", "LLY", "QQQ", "SPY", "WMT", "XLV", "XOM"]
    for symbol in held:
        tracker.track_position(symbol)

    assert sum(tracker.daily_order_count.values()) == 0
    assert tracker.can_place_order("MSFT") == (True, None)
    # The held symbols themselves stay in cooldown.
    allowed, reason = tracker.can_place_order("QQQ")
    assert allowed is False and "Cooldown" in reason

    # Orders this system really places still count.
    for i in range(10):
        tracker.record_order(f"NEW{i}")
    allowed, reason = tracker.can_place_order("MSFT")
    assert allowed is False and "Daily order limit" in reason


def test_track_position_keeps_an_existing_timestamp(tmp_path):
    tracker = OrderTracker(state_path=str(tmp_path / "order_tracker.json"))
    tracker.record_order("AAPL")
    first = tracker.last_order_time["AAPL"]
    tracker.track_position("AAPL")
    assert tracker.last_order_time["AAPL"] == first
    assert tracker.daily_order_count["AAPL"] == 1


# --- 4. Exits against a resting stop --------------------------------------

def _order(order_id, side="sell", order_type="stop", symbol="QQQ"):
    return SimpleNamespace(id=order_id, side=side, type=order_type, symbol=symbol)


def _execution_agent(open_orders_sequence, positions):
    """ExecutionAgent with a fake broker. `open_orders_sequence` is one list per read."""
    agent = ExecutionAgent.__new__(ExecutionAgent)
    agent.client = Mock()
    agent._correlation_id = "test"
    for name in ("log_info", "log_warning", "log_error", "log_debug"):
        setattr(agent, name, lambda *a, **k: None)
    reads = list(open_orders_sequence)
    agent.get_open_orders = Mock(side_effect=lambda symbol=None: reads.pop(0) if len(reads) > 1 else reads[0])
    agent.get_positions = Mock(return_value=positions)
    return agent


def test_release_for_exit_cancels_the_resting_stop_and_reports_the_free_quantity():
    stop = _order("stop-1")
    agent = _execution_agent(
        open_orders_sequence=[[stop], []],
        positions=[SimpleNamespace(symbol="QQQ", qty="15", qty_available="15")],
    )

    assert agent.release_for_exit("QQQ") == 15.0
    agent.client.cancel_order_by_id.assert_called_once_with("stop-1")


def test_release_for_exit_leaves_an_exit_in_flight_alone():
    agent = _execution_agent(
        open_orders_sequence=[[_order("mkt-1", order_type="market")]],
        positions=[SimpleNamespace(symbol="QQQ", qty="15", qty_available="0")],
    )

    assert agent.release_for_exit("QQQ") == 0.0
    agent.client.cancel_order_by_id.assert_not_called()


def test_release_for_exit_refuses_when_the_stop_will_not_cancel():
    stop = _order("stop-1")
    agent = _execution_agent(
        open_orders_sequence=[[stop]],  # still working on every read
        positions=[SimpleNamespace(symbol="QQQ", qty="15", qty_available="0")],
    )

    assert agent.release_for_exit("QQQ", wait_seconds=0.0) is None
    agent.get_positions.assert_not_called()


def test_release_for_exit_reports_flat_when_the_stop_already_filled():
    stop = _order("stop-1")
    agent = _execution_agent(open_orders_sequence=[[stop], []], positions=[])
    agent.client.cancel_order_by_id.side_effect = Exception("order is not cancelable")

    assert agent.release_for_exit("QQQ") == 0.0


def test_release_for_exit_refuses_when_orders_cannot_be_read():
    agent = _execution_agent(open_orders_sequence=[[]], positions=[])
    agent.get_open_orders = Mock(side_effect=Exception("broker down"))

    assert agent.release_for_exit("QQQ") is None
    agent.client.cancel_order_by_id.assert_not_called()


def _position_manager(execution_agent) -> PositionManager:
    return PositionManager(config=_config(), execution_agent=execution_agent,
                           data_agent=Mock(), database_manager=Mock())


def test_strategy_exit_sells_after_releasing_the_stop():
    execution = _execution_agent(open_orders_sequence=[[]], positions=[])
    execution.config = _config()
    execution.client.get_clock.return_value.is_open = True
    execution.release_for_exit = Mock()
    execution.process = Mock()
    execution.release_for_exit.return_value = 15.0
    execution.process.return_value = {"order_id": "exit-1", "status": "new", "filled_qty": 0}

    manager = _position_manager(execution)
    assert manager._execute_stop_loss("QQQ", 15.0, 654.41, reason="RSI > 70") is None

    execution.release_for_exit.assert_called_once_with("QQQ")
    request = execution.process.call_args.args[0]
    assert request["symbol"] == "QQQ" and request["quantity"] == 15.0 and request["side"] == "sell"
    recorded = manager.db_manager.log_trade.call_args.kwargs["execution_result"]
    assert recorded.order_id == "exit-1" and recorded.executed is False


def test_strategy_exit_reports_failure_when_the_stop_cannot_be_released():
    execution = _execution_agent(open_orders_sequence=[[]], positions=[])
    execution.config = _config()
    execution.client.get_clock.return_value.is_open = True
    execution.release_for_exit = Mock()
    execution.process = Mock()
    execution.release_for_exit.return_value = None

    assert _position_manager(execution)._execute_stop_loss("QQQ", 15.0, 654.41, reason="RSI > 70") is False
    execution.process.assert_not_called()


def test_strategy_exit_never_sells_more_than_the_broker_reports():
    execution = _execution_agent(open_orders_sequence=[[]], positions=[])
    execution.config = _config()
    execution.client.get_clock.return_value.is_open = True
    execution.release_for_exit = Mock()
    execution.process = Mock()
    execution.release_for_exit.return_value = 4.0
    execution.process.return_value = {"order_id": "exit-1", "status": "new", "filled_qty": 0}

    assert _position_manager(execution)._execute_stop_loss("QQQ", 15.0, 654.41, reason="RSI > 70") is None
    assert execution.process.call_args.args[0]["quantity"] == 4.0


def test_strategy_exit_sends_nothing_when_the_position_is_already_closed():
    execution = Mock()
    execution.submit_guarded_exit.return_value = {}

    assert _position_manager(execution)._execute_stop_loss("QQQ", 15.0, 654.41, reason="RSI > 70") is None
    execution.process.assert_not_called()


def _held_position(symbol="QQQ", qty="15", price="90", entry="100"):
    return SimpleNamespace(
        symbol=symbol, qty=qty, qty_available=qty,
        avg_entry_price=entry, current_price=price,
    )


@pytest.mark.parametrize("status", ["new", "accepted"])
def test_acknowledged_market_sell_stays_unexecuted(status):
    """A price on a new or accepted sell must not close the position early."""
    execution = Mock()
    execution.submit_guarded_exit.return_value = {
        "order_id": "exit-1", "status": status, "filled_qty": 15, "fill_price": 98.0,
    }
    db = Mock()
    manager = PositionManager(
        config=_config(), execution_agent=execution, data_agent=Mock(), database_manager=db,
    )

    assert manager._execute_stop_loss("QQQ", 15.0, 98.0, reason="Hard stop") is None

    recorded = db.log_trade.call_args.kwargs["execution_result"]
    assert recorded.order_status == status
    assert recorded.executed is False
    assert recorded.filled_qty == 0
    assert recorded.fill_price is None


@pytest.mark.parametrize("status", ["new", "accepted"])
def test_watchdog_keeps_a_submitted_sell_until_reconcile_records_the_fill(tmp_path, status):
    from models.audit import ExecutionResult
    from utils.database import DatabaseManager, TradeHistory

    config = _config(database=DatabaseConfig(url=f"sqlite:///{tmp_path / 'watchdog.db'}"))
    db = DatabaseManager(config=config)
    buy = TradingSignal(
        symbol="QQQ", action=SignalAction.BUY, strategy_name="MeanReversion",
        confidence=1.0, timestamp=datetime.now(), price=100.0, qty=15, approved=True,
    )
    bought = ExecutionResult(signal=buy, execution_time=datetime.now())
    bought.record_submission({
        "order_id": "buy-1", "status": "filled", "filled_qty": 15, "fill_price": 100.0,
    })
    db.log_trade(buy, execution_result=bought)

    execution = _execution_agent(open_orders_sequence=[[]], positions=[_held_position()])
    execution.config = config
    execution.client.get_clock.return_value.is_open = True
    execution.process = Mock(return_value={
        "order_id": "exit-1", "status": status, "filled_qty": 0,
    })
    broker_order = {
        "value": SimpleNamespace(id="exit-1", status=status, filled_qty="0", filled_avg_price=None),
    }
    execution.client.get_order_by_id.side_effect = lambda order_id: broker_order["value"]
    data = Mock()
    data.process.return_value = {}
    manager = PositionManager(
        config=config, execution_agent=execution, data_agent=data, database_manager=db,
    )

    first = manager.check_stops()

    assert first["positions_checked"] == 1
    assert first["symbols_exited"] == []
    assert first["stop_orders_placed"] == 0
    assert first["errors"] == []
    assert execution.process.call_count == 1
    assert [row["symbol"] for row in db.get_open_positions_with_strategy()] == ["QQQ"]
    with db.session() as session:
        stored = session.query(TradeHistory).filter_by(order_id="exit-1").one()
        assert stored.executed is False
        assert stored.fill_price is None

    second = manager.check_stops()

    assert second["symbols_exited"] == []
    assert second["errors"] == []
    assert execution.process.call_count == 1
    assert [row["symbol"] for row in db.get_open_positions_with_strategy()] == ["QQQ"]

    broker_order["value"] = SimpleNamespace(
        id="exit-1", status="filled", filled_qty="15", filled_avg_price="98.25",
    )
    execution.get_positions.return_value = []
    third = manager.check_stops()

    assert third["positions_checked"] == 0
    assert third["symbols_exited"] == []
    assert execution.process.call_count == 1
    with db.session() as session:
        stored = session.query(TradeHistory).filter_by(order_id="exit-1").one()
        assert stored.executed is True
        assert stored.qty == 15
        assert stored.fill_price == 98.25
    assert db.get_open_positions_with_strategy() == []


def test_watchdog_keeps_shares_protected_when_the_stop_will_not_cancel(monkeypatch):
    ticks = {"n": 0.0}

    def monotonic():
        ticks["n"] += 10.0
        return ticks["n"]

    monkeypatch.setattr("agents.execution_agent.time.monotonic", monotonic)
    monkeypatch.setattr("agents.execution_agent.time.sleep", lambda *_a, **_k: None)

    stop = _order("stop-1")
    execution = _execution_agent(open_orders_sequence=[[stop]], positions=[_held_position()])
    execution.config = _config()
    execution.client.get_clock.return_value.is_open = True
    execution.process = Mock(side_effect=AssertionError("market sell"))
    data = Mock()
    data.process.return_value = {}
    db = Mock()
    db.get_open_positions_with_strategy.return_value = []
    manager = PositionManager(
        config=_config(), execution_agent=execution, data_agent=data, database_manager=db,
    )

    first = manager.check_stops()
    second = manager.check_stops()

    assert first["symbols_exited"] == [] and second["symbols_exited"] == []
    assert first["stop_orders_placed"] == 0 and second["stop_orders_placed"] == 0
    assert any("Failed to execute stop-loss" in err for err in first["errors"])
    execution.process.assert_not_called()
    execution.client.cancel_order_by_id.assert_called_with("stop-1")
    assert execution.get_open_orders("QQQ") == [stop]


# --- Data requests and the risk gate --------------------------------------

def test_alpaca_window_ends_before_the_recent_sip_cutoff():
    now = datetime(2026, 12, 7, 14, 45, tzinfo=pytz.UTC)
    start, end = alpaca_request_window(None, now, now=now)
    assert end == now - timedelta(minutes=16)
    assert start == end - timedelta(days=365)

    historical_end = now - timedelta(days=10)
    _, end = alpaca_request_window(None, historical_end, now=now)
    assert end == historical_end


def test_a_short_limit_requests_the_newest_bars_not_the_oldest():
    now = datetime(2026, 12, 7, 14, 45, tzinfo=pytz.UTC)
    start, end, request_limit = alpaca_fetch_bounds(None, None, 40, "1Day", now=now)
    assert end == now - timedelta(minutes=16)
    assert (end - start).days < 120
    # The window holds fewer sessions than we ask for, so the newest day is included.
    assert request_limit > (end - start).days


def test_a_naive_end_is_not_labelled_utc():
    """datetime.now() is local wall time. Labelling it UTC is what hid the SIP 403."""
    now = datetime(2026, 12, 7, 18, 0, tzinfo=pytz.UTC)
    naive = datetime(2026, 12, 7, 9, 45)
    _, end = alpaca_request_window(None, naive, now=now)
    if datetime.now().astimezone().utcoffset() != timedelta(0):
        assert end != pytz.UTC.localize(naive)


def _signal(symbol, action, confidence=0.8, price=100.0):
    return TradingSignal(
        symbol=symbol, action=action, strategy_name="MeanReversion",
        confidence=confidence, timestamp=datetime.now(), price=price,
    )


def test_a_sell_is_approved_when_the_session_loss_blocks_buys():
    agent = RiskAgent(config=_config())
    agent._account_balance = 100_000.0
    agent._enforce_session_loss = True
    buy = _signal("AAPL", SignalAction.BUY)
    sell = _signal("MSFT", SignalAction.SELL, confidence=0.01)

    with patch("core.session_risk.buys_blocked", return_value=(True, "Session loss 6.00% has reached the 5.00% daily limit")):
        approved = agent.process([buy, sell])

    assert [s.symbol for s in approved] == ["MSFT"]
    assert approved[0].qty is None
    assert buy.approved is False


def test_gross_exposure_cap_counts_positions_with_an_exit_in_flight():
    agent = RiskAgent(config=_config())
    agent._account_balance = 100_000.0
    agent.max_risk_per_trade = 0.04
    agent.max_gross_exposure = 1.0
    agent._execution_agent = Mock()
    agent._execution_agent.get_positions.return_value = [
        SimpleNamespace(symbol="SPY", market_value="90000")
    ]
    agent._execution_agent.get_open_orders.return_value = []

    with pytest.raises(RiskCheckError, match="gross exposure"):
        agent.calculate_position_sizing(_signal("AAPL", SignalAction.BUY), num_symbols=2)

    agent._execution_agent.get_open_orders.return_value = [
        SimpleNamespace(symbol="SPY", side="sell", type="market")
    ]
    with pytest.raises(RiskCheckError, match="gross exposure"):
        agent.calculate_position_sizing(_signal("AAPL", SignalAction.BUY), num_symbols=2)


def test_atr_stop_reads_bars_through_process_and_the_exit_is_recorded():
    bars = []
    for i in range(40):
        price = 100.0 + (i % 4) * 0.3
        stamp = ET.localize(datetime(2026, 10, 1) + timedelta(days=i))
        bars.append(Bar(timestamp=stamp, open=price, high=price + 0.4, low=price - 0.4,
                        close=price, volume=1_000_000, symbol="QQQ", timeframe="1Day"))
    data = Mock()
    data.process.return_value = {"QQQ": MarketData(symbol="QQQ", bars=bars)}
    data.fetch_data.side_effect = AssertionError("fetch_data does not exist")
    db = Mock()
    execution = Mock()
    execution.release_for_exit.return_value = 15.0
    execution.submit_guarded_exit.return_value = {"order_id": "exit-9", "status": "new"}
    manager = PositionManager(config=_config(), execution_agent=execution, data_agent=data, database_manager=db)

    stop = manager._calculate_stop_price("QQQ", 100.0, 100.0, "MeanReversion")

    assert stop is not None and stop > 95.0
    data.process.assert_called()
    assert manager._execute_stop_loss("QQQ", 15.0, 98.0, reason="RSI > 70") is None
    db.log_trade.assert_called_once()
    recorded = db.log_trade.call_args.args[0]
    assert recorded.symbol == "QQQ" and recorded.action == SignalAction.SELL
    execution_result = db.log_trade.call_args.kwargs["execution_result"]
    assert execution_result.order_id == "exit-9"
    assert execution_result.executed is False


def test_record_equity_writes_one_snapshot_and_swallows_a_database_error():
    db = Mock()
    record_equity(db, SimpleNamespace(equity="101344.31", cash="67098.75", buying_power="364282.56"))
    assert db.log_equity_snapshot.call_args.kwargs["equity"] == pytest.approx(101344.31)

    db.log_equity_snapshot.side_effect = RuntimeError("disk full")
    record_equity(db, SimpleNamespace(equity=1.0))
