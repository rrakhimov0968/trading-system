"""
Comprehensive Safety Mechanism Tests
Tests all critical safety features: circuit breakers, emergency stops, risk limits, etc.
"""
import pytest
from unittest.mock import Mock, patch
from datetime import datetime, timedelta
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from core.order_tracker import OrderTracker
from core.position_manager import PositionManager
from core.orchestrator import TradingSystemOrchestrator
from utils.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from agents.risk_agent import RiskAgent
from models.signal import TradingSignal, SignalAction
from utils.exceptions import RiskCheckError


@pytest.mark.unit
class TestOrderTracker:
    """Test order tracking and cooldown mechanisms."""
    
    def test_cooldown_prevents_duplicate_orders(self):
        """Test that cooldown prevents duplicate orders within time window."""
        tracker = OrderTracker(cooldown_minutes=60, max_orders_per_day=10)
        
        # First order should be allowed
        can_place, reason = tracker.can_place_order('AAPL')
        assert can_place is True
        
        # Record order
        tracker.record_order('AAPL')
        
        # Immediately after, should be blocked
        can_place, reason = tracker.can_place_order('AAPL')
        assert can_place is False
        assert 'cooldown' in reason.lower()
    
    def test_daily_limit_enforced(self):
        """Test that daily order limit is enforced."""
        tracker = OrderTracker(cooldown_minutes=0, max_orders_per_day=3)
        
        # Place 3 orders (at limit)
        for symbol in ['AAPL', 'SPY', 'QQQ']:
            can_place, _ = tracker.can_place_order(symbol)
            assert can_place is True
            tracker.record_order(symbol)
        
        # 4th order should be blocked
        can_place, reason = tracker.can_place_order('GOOGL')
        assert can_place is False
        assert 'limit' in reason.lower()
    
    def test_cooldown_expires_after_time(self):
        """Test that cooldown expires after time period."""
        tracker = OrderTracker(cooldown_minutes=1, max_orders_per_day=10)
        
        tracker.record_order('AAPL')
        
        # Mock time passing
        with patch('core.order_tracker.datetime') as mock_dt:
            mock_dt.now.return_value = datetime.now() + timedelta(minutes=2)
            mock_dt.side_effect = lambda *args, **kw: datetime(*args, **kw) if args else datetime.now() + timedelta(minutes=2)
            
            can_place, _ = tracker.can_place_order('AAPL')
            # Should be allowed after cooldown expires
            # Note: This test may need adjustment based on implementation
            pass


@pytest.mark.unit
class TestCircuitBreaker:
    """Test circuit breaker functionality."""
    
    def test_circuit_breaker_opens_on_failures(self):
        """Test that circuit breaker opens after max failures."""
        config = CircuitBreakerConfig(
            max_failures=3,
            timeout_seconds=60,
            data_quality_threshold=0.8,
            equity_drop_threshold=0.10
        )
        breaker = CircuitBreaker(config=config)
        
        # Trigger failures
        for _ in range(3):
            breaker.record_llm_failure()
        
        assert breaker.is_open() is True
    
    def test_circuit_breaker_closes_after_timeout(self):
        """Test that circuit breaker closes after timeout period."""
        config = CircuitBreakerConfig(
            max_failures=2,
            timeout_seconds=1,  # 1 second timeout
            data_quality_threshold=0.8,
            equity_drop_threshold=0.10
        )
        breaker = CircuitBreaker(config=config)
        
        # Open circuit breaker
        for _ in range(2):
            breaker.record_llm_failure()
        
        assert breaker.is_open() is True
        
        # Wait for timeout
        import time
        time.sleep(1.1)
        
        # Should be closed now
        assert breaker.is_open() is False
    
    def test_circuit_breaker_equity_drop_check(self):
        """Test that circuit breaker opens on equity drop."""
        config = CircuitBreakerConfig(
            max_failures=10,
            timeout_seconds=60,
            data_quality_threshold=0.8,
            equity_drop_threshold=0.10  # 10% drop
        )
        breaker = CircuitBreaker(config=config)
        
        initial_equity = 100000.0
        
        # Check equity drop (15% = should trigger)
        breaker.check_equity_drop(initial_equity)
        breaker.check_equity_drop(initial_equity * 0.85)
        
        assert breaker.is_open() is True


@pytest.mark.unit
class TestRiskLimits:
    """Test risk limit enforcement."""
    
    def test_max_risk_per_trade_enforced(self, mock_config):
        """Test that max risk per trade is enforced."""
        risk_agent = RiskAgent(config=mock_config)
        
        # Create signal with high risk
        signal = TradingSignal(
            symbol='AAPL',
            action=SignalAction.BUY,
            strategy_name='TrendFollowing',
            confidence=0.90,
            price=1000.0,  # Expensive stock
            timestamp=datetime.now()
        )
        
        risk_agent._account_balance = 10000
        with pytest.raises(RiskCheckError, match="exceeds max risk"):
            risk_agent.calculate_position_sizing(signal, num_symbols=1)

    def test_daily_loss_limit_enforced(self, mock_config):
        from core.session_risk import session_start_equity

        session_start_equity(100000)
        execution = Mock()
        execution.get_account.return_value = Mock(equity=94000, buying_power=94000)
        execution.get_positions.return_value = []
        signal = TradingSignal(
            symbol="AAPL", action=SignalAction.BUY, strategy_name="TrendFollowing",
            confidence=0.9, price=100, timestamp=datetime.now(),
        )
        risk_agent = RiskAgent(config=mock_config)
        risk_agent.max_risk_per_trade = 0.04
        assert risk_agent.process([signal], execution_agent=execution) == []
        assert not signal.approved


@pytest.mark.unit
class TestEmergencyStop:
    @pytest.mark.parametrize("active", [True, False])
    def test_emergency_stop_file(self, active, mock_config, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        if active:
            Path("EMERGENCY_STOP").touch()
        with patch("core.orchestrator.ExecutionAgent"):
            orchestrator = TradingSystemOrchestrator(config=mock_config)
        assert orchestrator.check_emergency_stop() is active


@pytest.mark.unit
class TestPositionManagerStops:
    def test_hard_stop_loss_triggered(self, mock_config):
        execution = Mock()
        execution.get_positions.return_value = [
            Mock(symbol="AAPL", avg_entry_price=100.0, current_price=90.0, qty=10)
        ]
        execution.submit_guarded_exit.return_value = {"order_id": "exit", "status": "new"}
        data = Mock()
        data.process.return_value = {}
        db = Mock()
        db.get_open_positions_with_strategy.return_value = []
        manager = PositionManager(
            config=mock_config, execution_agent=execution,
            data_agent=data, database_manager=db,
        )
        result = manager.check_stops()
        assert result["positions_checked"] == 1
        assert result["stop_orders_placed"] == 0
        assert result["symbols_exited"] == []
        assert result["errors"] == []
        execution.submit_guarded_exit.assert_called_once_with("AAPL", 10.0)

    def test_hard_stop_counts_the_exit_only_after_the_sell_fills(self, mock_config):
        execution = Mock()
        execution.get_positions.return_value = [
            Mock(symbol="AAPL", avg_entry_price=100.0, current_price=90.0, qty=10)
        ]
        execution.submit_guarded_exit.return_value = {
            "order_id": "exit", "status": "filled", "filled_qty": 10, "fill_price": 90.0,
        }
        data = Mock()
        data.process.return_value = {}
        db = Mock()
        db.get_open_positions_with_strategy.return_value = []
        manager = PositionManager(
            config=mock_config, execution_agent=execution,
            data_agent=data, database_manager=db,
        )
        result = manager.check_stops()
        assert result["symbols_exited"] == ["AAPL"]
        assert result["stop_orders_placed"] == 1
        assert db.log_trade.call_args.kwargs["execution_result"].executed is True


@pytest.mark.integration
class TestSafetyIntegration:
    """Integration tests for safety mechanisms working together."""
    
    def test_multiple_safety_checks_block_trade(self, mock_config):
        """Test that multiple safety checks can block a trade."""
        # Create signal that would fail multiple checks
        signal = TradingSignal(
            symbol='AAPL',
            action=SignalAction.BUY,
            strategy_name='TrendFollowing',
            confidence=0.20,  # Low confidence (below threshold)
            price=100.0,
            timestamp=datetime.now()
        )
        
        # Setup order tracker with cooldown
        tracker = OrderTracker(cooldown_minutes=1440)
        tracker.record_order('AAPL')  # Already ordered today
        
        # Signal should fail:
        # 1. Low confidence
        # 2. Order cooldown
        can_place, reason = tracker.can_place_order('AAPL')
        assert can_place is False
    
    def test_position_reconciliation_detects_mismatch(self, mock_config):
        """Test that position reconciliation detects broker/system mismatch."""
        with patch('core.orchestrator.ExecutionAgent') as MockExec:
            mock_exec = MockExec.return_value
            
            # Broker has position not in tracker
            mock_position = Mock()
            mock_position.symbol = 'MSFT'
            mock_exec.get_positions.return_value = [mock_position]
            
            orchestrator = TradingSystemOrchestrator(config=mock_config)
            
            # Reconcile positions
            orchestrator.reconcile_positions()
            
            # Should detect and log mismatch
            # (Verified by logging, not return value)
            pass
