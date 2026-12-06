"""Guards that must hold before a paper dry run or live capital."""
from datetime import datetime
from unittest.mock import Mock, patch

import pandas as pd
import pytest
import pytz

from core.market_hours import is_market_open
from core.session_risk import buys_blocked, session_start_equity
from core.strategies.indicators import calculate_atr, calculate_donchian_channels
from utils.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from utils.database import _redact_db_url


@pytest.fixture
def risk_state(tmp_path, monkeypatch):
    monkeypatch.setenv("RISK_STATE_PATH", str(tmp_path / "risk_session.json"))


def test_atr_is_a_series():
    index = pd.date_range("2024-01-01", periods=30, freq="B")
    close = pd.Series(range(100, 130), index=index, dtype=float)
    high = close + 1
    low = close - 1
    atr = calculate_atr(high, low, close, period=14)
    assert isinstance(atr, pd.Series)
    assert atr.notna().sum() > 0


def test_donchian_excludes_the_current_bar():
    high = pd.Series([1, 2, 3, 4, 9], dtype=float)
    low = pd.Series([1, 1, 1, 1, 1], dtype=float)
    upper, _lower = calculate_donchian_channels(high, low, period=3)
    # Prior window max is 4. Today's 9 must not be able to "break" a band that includes itself.
    assert upper.iloc[-1] == 4
    assert high.iloc[-1] > upper.iloc[-1]


def test_equity_halt_does_not_expire(risk_state):
    breaker = CircuitBreaker(CircuitBreakerConfig(timeout_seconds=0, equity_drop_threshold=0.10))
    assert breaker.check_equity_drop(100_000) is False
    assert breaker.check_equity_drop(80_000) is True
    assert breaker.is_open() is True
    # Timeout is zero, which used to flip the breaker to half-open immediately.
    assert breaker.is_open() is True


def test_session_loss_survives_a_new_object(risk_state):
    assert session_start_equity(100_000) == 100_000
    blocked, reason = buys_blocked(94_000, max_daily_loss=0.05)
    assert blocked is True
    assert "5.00%" in reason


def test_holiday_and_close_are_not_open():
    et = pytz.timezone("US/Eastern")
    christmas = et.localize(datetime(2026, 12, 25, 10, 0))
    assert is_market_open(now=christmas) is False
    at_close = et.localize(datetime(2026, 12, 2, 16, 0))
    assert is_market_open(now=at_close) is False
    during = et.localize(datetime(2026, 12, 2, 10, 0))
    assert is_market_open(now=during) is True


def test_database_url_redacts_password():
    assert _redact_db_url("postgresql://trader:s3cret@localhost/trading") == (
        "postgresql://trader:***@localhost/trading"
    )


def test_ambiguous_submit_reuses_the_existing_order(mock_config):
    from agents.execution_agent import ExecutionAgent

    agent = ExecutionAgent.__new__(ExecutionAgent)
    agent.client = Mock()
    agent._correlation_id = "test"
    agent.log_warning = lambda *args, **kwargs: None
    existing = Mock(id="order-1")
    agent.client.submit_order.side_effect = TimeoutError("timed out")
    agent.client.get_order_by_client_id.return_value = existing

    order_data = Mock(client_order_id="notional-AAPL-abc")
    assert agent._submit_idempotent(order_data) is existing
    assert agent.client.submit_order.call_count == 1


def test_missing_quote_does_not_submit(mock_config):
    from agents.execution_agent import ExecutionAgent
    from models.enums import OrderSide

    agent = ExecutionAgent.__new__(ExecutionAgent)
    agent.client = Mock()
    agent.config = mock_config
    agent._correlation_id = "test"
    agent._market_data_client = Mock()
    agent._market_data_client.get_stock_latest_quote.return_value = {}
    agent.log_info = lambda *args, **kwargs: None
    agent.log_warning = lambda *args, **kwargs: None
    agent.log_error = lambda *args, **kwargs: None
    agent.validate_fractional_support = lambda: True

    result = agent.place_order_with_fallback("AAPL", 1.5, OrderSide.BUY, "market")
    assert result is None
    agent.client.submit_order.assert_not_called()


def test_two_fills_do_not_share_a_primary_key(mock_config):
    from config.settings import DatabaseConfig
    from models.signal import TradingSignal, SignalAction
    from utils.database import DatabaseManager

    mock_config.database = DatabaseConfig(url="sqlite:///:memory:")
    db = DatabaseManager(config=mock_config)
    shared = "iteration-1"
    for symbol in ("AAPL", "MSFT"):
        db.log_trade(
            TradingSignal(
                symbol=symbol,
                action=SignalAction.BUY,
                strategy_name="TrendFollowing",
                confidence=0.8,
                price=100.0,
                qty=1,
                timestamp=datetime.now(),
            ),
            correlation_id=shared,
        )
    trades = db.get_trade_history()
    assert len(trades) == 2
    assert {t.symbol for t in trades} == {"AAPL", "MSFT"}


@pytest.mark.parametrize("invalid_state", ["{broken", "[]"])
def test_corrupt_session_state_blocks_entries_without_rewriting_baseline(tmp_path, monkeypatch, invalid_state):
    from core.session_risk import buys_blocked

    state = tmp_path / "invalid-risk-state.json"
    state.write_text(invalid_state)
    monkeypatch.setenv("RISK_STATE_PATH", str(state))
    blocked, reason = buys_blocked(100_000, 0.05)
    assert blocked
    assert "baseline" in reason
    assert state.read_text() == invalid_state


@pytest.mark.parametrize("setup, expected", [
    ("wrong_mode", "routing disagrees"),
    ("unknown_host", "URL override"),
    ("live_disabled", "ALLOW_LIVE_TRADING"),
])
def test_unsafe_routing_is_rejected_before_client_construction(mock_config, monkeypatch, setup, expected):
    from agents.execution_agent import ExecutionAgent
    from config.settings import TradingMode
    from utils.exceptions import ExecutionError

    monkeypatch.delenv("ALLOW_LIVE_TRADING", raising=False)
    if setup == "wrong_mode":
        mock_config.alpaca.paper = False
    elif setup == "unknown_host":
        mock_config.alpaca.base_url = "https://example.invalid"
    else:
        mock_config.alpaca.paper = False
        mock_config.trading_mode = TradingMode.LIVE
    with patch("agents.execution_agent.TradingClient") as trading_client:
        with pytest.raises(ExecutionError, match=expected):
            ExecutionAgent(config=mock_config)
    trading_client.assert_not_called()
