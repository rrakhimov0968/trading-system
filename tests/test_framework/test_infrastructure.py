"""
Test Infrastructure - Shared fixtures and utilities for comprehensive testing.
"""
import pytest
from unittest.mock import Mock, MagicMock, patch
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config.settings import AlpacaConfig, AppConfig, DataProviderConfig, DatabaseConfig, LogLevel, TradingMode
from models.market_data import MarketData, Bar
from models.signal import TradingSignal, SignalAction
from agents.base import BaseAgent


@pytest.fixture
def mock_config(tmp_path):
    """Create a mock configuration for testing."""
    config = AppConfig(
        trading_mode=TradingMode.PAPER,
        symbols=['SPY', 'QQQ', 'AAPL'],
        log_level=LogLevel.DEBUG,
        alpaca=AlpacaConfig(api_key='test', secret_key='test', paper=True),
        database=DatabaseConfig(url=f'sqlite:///{tmp_path / "framework.db"}'),
        data_provider=DataProviderConfig.yahoo_from_env()
    )
    return config


@pytest.fixture
def sample_market_data():
    """Create sample market data for testing."""
    def _create_data(symbol: str = "AAPL", num_bars: int = 252, trend: str = "up"):
        """Create market data with optional trend."""
        bars = []
        base_price = 150.0
        
        for i in range(num_bars):
            if trend == "up":
                price = base_price + (i * 0.2) + np.random.normal(0, 0.5)
            elif trend == "down":
                price = base_price - (i * 0.2) + np.random.normal(0, 0.5)
            else:  # sideways
                price = base_price + np.random.normal(0, 1.0)
            
            bars.append(Bar(
                timestamp=datetime.now() - timedelta(days=num_bars - i),
                open=max(0.01, price - 0.5),
                high=max(0.01, price + 1.0),
                low=max(0.01, price - 1.0),
                close=max(0.01, price),
                volume=1000000 + int(np.random.normal(0, 100000)),
                symbol=symbol
            ))
        
        return MarketData(symbol=symbol, bars=bars)
    
    return _create_data


@pytest.fixture
def sample_signals():
    """Create sample trading signals for testing."""
    signals = [
        TradingSignal(
            symbol='AAPL',
            action=SignalAction.BUY,
            strategy_name='TrendFollowing',
            confidence=0.75,
            price=150.0,
            timestamp=datetime.now()
        ),
        TradingSignal(
            symbol='SPY',
            action=SignalAction.BUY,
            strategy_name='MeanReversion',
            confidence=0.65,
            price=450.0,
            timestamp=datetime.now()
        ),
        TradingSignal(
            symbol='QQQ',
            action=SignalAction.SELL,
            strategy_name='Breakout',
            confidence=0.80,
            price=380.0,
            timestamp=datetime.now()
        )
    ]
    return signals


@pytest.fixture
def mock_execution_agent():
    """Create a mock execution agent for testing."""
    agent = Mock()
    agent.get_account.return_value = Mock(
        equity=100000.0,
        cash=50000.0,
        buying_power=200000.0
    )
    agent.get_positions.return_value = []
    agent.place_market_order.return_value = Mock(
        id='order_123',
        status=Mock(value='FILLED'),
        filled_avg_price=150.0
    )
    return agent


@pytest.fixture
def mock_data_agent():
    """Create a mock data agent for testing."""
    agent = Mock()
    return agent


@pytest.fixture
def mock_account():
    """Create a mock account object."""
    account = Mock()
    account.equity = 100000.0
    account.cash = 50000.0
    account.buying_power = 200000.0
    return account


@pytest.fixture
def mock_positions():
    """Create mock positions."""
    positions = []
    return positions


@pytest.fixture
def mock_position_with_data():
    """Create a mock position with entry data."""
    def _create(symbol: str, qty: int, entry_price: float, current_price: float):
        pos = Mock()
        pos.symbol = symbol
        pos.qty = qty
        pos.avg_entry_price = entry_price
        pos.current_price = current_price
        return pos
    return _create


@pytest.fixture(autouse=True)
def reset_environment():
    """Reset environment variables before each test."""
    import os
    # Store original values
    original_env = {}
    test_env_vars = [
        'TRADING_MODE', 'ALPACA_API_KEY', 'ALPACA_SECRET_KEY',
        'ENABLE_REGIME_FILTER', 'STRICT_REGIME'
    ]
    
    for var in test_env_vars:
        original_env[var] = os.environ.get(var)
        if var in os.environ:
            del os.environ[var]
    
    yield
    
    # Restore original values
    for var, value in original_env.items():
        if value is not None:
            os.environ[var] = value
        elif var in os.environ:
            del os.environ[var]


class MockMarketDataProvider:
    """Mock provider for market data in tests."""
    
    @staticmethod
    def create_trending_data(symbol: str, days: int = 252, trend: float = 0.001) -> MarketData:
        """Create trending market data."""
        bars = []
        base_price = 100.0
        
        for i in range(days):
            price = base_price * (1 + trend) ** i + np.random.normal(0, 0.5)
            bars.append(Bar(
                timestamp=datetime.now() - timedelta(days=days - i),
                open=max(0.01, price - 0.5),
                high=max(0.01, price + 1.0),
                low=max(0.01, price - 1.0),
                close=max(0.01, price),
                volume=1000000,
                symbol=symbol
            ))
        
        return MarketData(symbol=symbol, bars=bars)
    
    @staticmethod
    def create_volatile_data(symbol: str, days: int = 252, volatility: float = 0.02) -> MarketData:
        """Create volatile (choppy) market data."""
        bars = []
        base_price = 100.0
        
        for i in range(days):
            price = base_price + np.random.normal(0, base_price * volatility)
            bars.append(Bar(
                timestamp=datetime.now() - timedelta(days=days - i),
                open=max(0.01, price - 0.5),
                high=max(0.01, price + abs(np.random.normal(0, base_price * volatility))),
                low=max(0.01, price - abs(np.random.normal(0, base_price * volatility))),
                close=max(0.01, price),
                volume=1000000,
                symbol=symbol
            ))
        
        return MarketData(symbol=symbol, bars=bars)
    
    @staticmethod
    def create_insufficient_data(symbol: str, days: int = 10) -> MarketData:
        """Create insufficient data (for testing edge cases)."""
        bars = []
        base_price = 100.0
        
        for i in range(days):
            price = base_price + np.random.normal(0, 1)
            bars.append(Bar(
                timestamp=datetime.now() - timedelta(days=days - i),
                open=price - 0.5,
                high=price + 1.0,
                low=price - 1.0,
                close=price,
                volume=1000000,
                symbol=symbol
            ))
        
        return MarketData(symbol=symbol, bars=bars)


@pytest.fixture
def market_data_provider():
    """Fixture for market data provider."""
    return MockMarketDataProvider


class AssertionHelpers:
    """Helper methods for test assertions."""
    
    @staticmethod
    def assert_signal_valid(signal: TradingSignal):
        """Assert that a signal is valid."""
        assert signal is not None
        assert signal.symbol is not None
        assert signal.action in [SignalAction.BUY, SignalAction.SELL, SignalAction.HOLD]
        assert 0.0 <= signal.confidence <= 1.0
        assert signal.price > 0
        assert signal.timestamp is not None
    
    @staticmethod
    def assert_position_size_valid(qty: Optional[float], price: float, account_value: float):
        """Assert that position size is within valid bounds."""
        if qty is None or qty == 0:
            return  # Valid to skip/reject
        
        position_value = qty * price
        # Position should not exceed 50% of account (safety check)
        assert position_value <= account_value * 0.5, f"Position too large: ${position_value} > 50% of ${account_value}"
        assert qty > 0, "Quantity should be positive"
        assert position_value > 0, "Position value should be positive"
    
    @staticmethod
    def assert_risk_limits_respected(signal: TradingSignal, risk_amount: float, account_value: float):
        """Assert that risk limits are respected."""
        max_risk_per_trade = account_value * 0.02  # 2% default
        assert risk_amount <= max_risk_per_trade, f"Risk ${risk_amount} exceeds 2% limit ${max_risk_per_trade}"


@pytest.fixture
def assert_helpers():
    """Fixture for assertion helpers."""
    return AssertionHelpers
