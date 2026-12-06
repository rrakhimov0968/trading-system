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
from agents.data_agent import DataAgent
from agents.execution_agent import ExecutionAgent
from config.settings import AlpacaConfig, AppConfig, DatabaseConfig, LLMConfig, LogLevel, TradingMode
from core import market_hours
from core.order_tracker import OrderTracker
from core.position_manager import PositionManager
from models.market_data import Bar, MarketData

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
    execution = Mock()
    execution.release_for_exit.return_value = 15.0
    execution.process.return_value = {"order_id": "exit-1"}

    assert _position_manager(execution)._execute_stop_loss("QQQ", 15.0, 654.41, reason="RSI > 70") is True

    execution.release_for_exit.assert_called_once_with("QQQ")
    request = execution.process.call_args.args[0]
    assert request["symbol"] == "QQQ" and request["quantity"] == 15.0 and request["side"] == "sell"


def test_strategy_exit_reports_failure_when_the_stop_cannot_be_released():
    execution = Mock()
    execution.release_for_exit.return_value = None

    assert _position_manager(execution)._execute_stop_loss("QQQ", 15.0, 654.41, reason="RSI > 70") is False
    execution.process.assert_not_called()


def test_strategy_exit_never_sells_more_than_the_broker_reports():
    execution = Mock()
    execution.release_for_exit.return_value = 4.0
    execution.process.return_value = {"order_id": "exit-1"}

    assert _position_manager(execution)._execute_stop_loss("QQQ", 15.0, 654.41, reason="RSI > 70") is True
    assert execution.process.call_args.args[0]["quantity"] == 4.0


def test_strategy_exit_sends_nothing_when_the_position_is_already_closed():
    execution = Mock()
    execution.release_for_exit.return_value = 0.0

    assert _position_manager(execution)._execute_stop_loss("QQQ", 15.0, 654.41, reason="RSI > 70") is True
    execution.process.assert_not_called()
