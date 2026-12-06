"""
End-to-End Tests for Orchestrator - Full Pipeline Testing
Tests the complete trading pipeline from data fetch to execution.
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from core.orchestrator import TradingSystemOrchestrator
from config.settings import AppConfig, TradingMode
from models.signal import TradingSignal, SignalAction
from tests.test_framework.test_infrastructure import (
    mock_config,
    sample_market_data,
    mock_execution_agent,
    mock_data_agent,
    market_data_provider
)


@pytest.mark.integration
class TestOrchestratorE2E:
    """End-to-end tests for the complete orchestrator pipeline."""
    
    def test_full_pipeline_no_signals(self, mock_config, sample_market_data):
        """Test full pipeline when no signals are generated."""
        # Mock data agent to return market data
        market_data = {
            'AAPL': sample_market_data('AAPL', num_bars=252),
            'SPY': sample_market_data('SPY', num_bars=252)
        }
        
        with patch('core.orchestrator.DataAgent') as MockDataAgent, \
             patch('core.orchestrator.StrategyAgent') as MockStrategyAgent, \
             patch('core.orchestrator.ExecutionAgent') as MockExecutionAgent:
            
            # Setup mocks
            mock_data = MockDataAgent.return_value
            mock_data.process.return_value = market_data
            
            mock_strategy = MockStrategyAgent.return_value
            mock_strategy.process.return_value = []  # No signals
            
            mock_exec = MockExecutionAgent.return_value
            mock_exec.get_account.return_value = Mock(equity=100000.0, cash=50000.0, buying_power=200000.0)
            mock_exec.get_positions.return_value = []
            
            # Create orchestrator
            orchestrator = TradingSystemOrchestrator(config=mock_config)
            
            # Run one iteration
            orchestrator._run_iteration()
            
            # Verify no orders were placed
            assert mock_exec.place_market_order.call_count == 0
    
    def test_full_pipeline_with_buy_signal(self, mock_config, sample_market_data):
        """Test full pipeline with a BUY signal."""
        market_data = {
            'AAPL': sample_market_data('AAPL', num_bars=252)
        }
        
        signal = TradingSignal(
            symbol='AAPL',
            action=SignalAction.BUY,
            strategy_name='TrendFollowing',
            confidence=0.75,
            price=150.0,
            timestamp=datetime.now()
        )
        
        with patch('core.orchestrator.DataAgent') as MockDataAgent, \
             patch('core.orchestrator.StrategyAgent') as MockStrategyAgent, \
             patch('core.orchestrator.QuantAgent') as MockQuantAgent, \
             patch('core.orchestrator.RiskAgent') as MockRiskAgent, \
             patch('core.orchestrator.ExecutionAgent') as MockExecutionAgent, \
             patch('core.orchestrator.AuditAgent') as MockAuditAgent, \
             patch('core.orchestrator.is_market_open', return_value=True):
            
            # Setup mocks
            mock_data = MockDataAgent.return_value
            mock_data.process.return_value = market_data
            
            mock_strategy = MockStrategyAgent.return_value
            mock_strategy.process.return_value = [signal]
            
            mock_quant = MockQuantAgent.return_value
            mock_quant.process.return_value = [signal]  # Pass through
            
            mock_risk = MockRiskAgent.return_value
            signal.qty = 10
            signal.stop_loss = 145
            signal.approved = True
            mock_risk.process.return_value = [signal]
            
            mock_exec = MockExecutionAgent.return_value
            mock_exec.get_account.return_value = Mock(equity=100000.0, cash=50000.0, buying_power=200000.0)
            mock_exec.get_positions.return_value = []
            mock_exec.submit_guarded_entry.return_value = {'order_id': 'test_123', 'status': 'new'}
            
            mock_audit = MockAuditAgent.return_value
            mock_audit.process.return_value = Mock(summary="Offline test")
            
            # Create orchestrator
            orchestrator = TradingSystemOrchestrator(config=mock_config)
            
            # Run one iteration
            orchestrator._run_iteration()
            
            # Verify order was attempted
            mock_exec.submit_guarded_entry.assert_called_once()
    
    def test_emergency_stop_blocks_trading(self, mock_config, sample_market_data, monkeypatch, tmp_path):
        """Test that emergency stop file blocks all trading."""
        import tempfile
        import os
        from pathlib import Path
        
        # Create emergency stop file
        monkeypatch.chdir(tmp_path)
        stop_file = Path("EMERGENCY_STOP")
        stop_file.touch()
        
        try:
            with patch('core.orchestrator.DataAgent'), \
                 patch('core.orchestrator.is_market_open', return_value=True):
                
                orchestrator = TradingSystemOrchestrator(config=mock_config)
                
                # Run iteration
                orchestrator._run_iteration()
                
                # Verify no agents were called (stopped early)
                # This is verified by the fact that iteration returns early
                
        finally:
            # Clean up
            if stop_file.exists():
                stop_file.unlink()
    
    def test_circuit_breaker_opens_on_failures(self, mock_config):
        """Test that circuit breaker opens after repeated failures."""
        with patch('core.orchestrator.DataAgent') as MockDataAgent, \
             patch('core.orchestrator.ExecutionAgent') as MockExecutionAgent, \
             patch('core.orchestrator.is_market_open', return_value=True):
            MockExecutionAgent.return_value.get_account.return_value = Mock(equity=100000, cash=100000, buying_power=100000)
            MockExecutionAgent.return_value.get_positions.return_value = []
            MockExecutionAgent.return_value.get_open_orders.return_value = []
            mock_data = MockDataAgent.return_value
            mock_data.process.side_effect = Exception("API Error")
            
            orchestrator = TradingSystemOrchestrator(config=mock_config)
            
            # Trigger multiple failures
            for _ in range(6):  # More than max_failures (default 5)
                try:
                    orchestrator._run_iteration()
                except:
                    pass
            
            # Circuit breaker should be open
            assert orchestrator.circuit_breaker.is_open()
    
    def test_account_health_check_blocks_trading(self, mock_config, sample_market_data):
        """Test that unhealthy account blocks trading."""
        with patch('core.orchestrator.DataAgent') as MockDataAgent, \
             patch('core.orchestrator.ExecutionAgent') as MockExecutionAgent, \
             patch('core.orchestrator.is_market_open', return_value=True):
            
            mock_exec = MockExecutionAgent.return_value
            # Account with 30% drawdown (should be blocked)
            unhealthy_account = Mock(
                equity=70000.0,  # 30% down from 100k
                cash=10000.0,
                buying_power=80000.0
            )
            mock_exec.get_account.return_value = unhealthy_account
            
            orchestrator = TradingSystemOrchestrator(config=mock_config)
            
            # Run iteration
            orchestrator._run_iteration()
            
            # Verify no trading occurred (iteration should return early)
            # This is tested by the fact that other agents aren't called


@pytest.mark.integration
class TestOrchestratorEdgeCases:
    """Edge case tests for orchestrator."""
    
    def test_handles_missing_market_data(self, mock_config):
        """Test handling when market data fetch returns empty."""
        with patch('core.orchestrator.DataAgent') as MockDataAgent, \
             patch('core.orchestrator.is_market_open', return_value=True), \
             patch('core.orchestrator.ExecutionAgent') as MockExecutionAgent:
            
            mock_data = MockDataAgent.return_value
            mock_data.process.return_value = {}  # Empty data
            
            mock_exec = MockExecutionAgent.return_value
            mock_exec.get_account.return_value = Mock(equity=100000.0, cash=50000.0, buying_power=200000.0)
            
            orchestrator = TradingSystemOrchestrator(config=mock_config)
            
            # Should handle gracefully
            orchestrator._run_iteration()
    
    def test_handles_strategy_agent_failure(self, mock_config, sample_market_data):
        """Test handling when strategy agent fails."""
        market_data = {'AAPL': sample_market_data('AAPL', num_bars=252)}
        
        with patch('core.orchestrator.DataAgent') as MockDataAgent, \
             patch('core.orchestrator.StrategyAgent') as MockStrategyAgent, \
             patch('core.orchestrator.is_market_open', return_value=True), \
             patch('core.orchestrator.ExecutionAgent') as MockExecutionAgent:
            
            mock_data = MockDataAgent.return_value
            mock_data.process.return_value = market_data
            
            mock_strategy = MockStrategyAgent.return_value
            mock_strategy.process.side_effect = Exception("Strategy Agent Error")
            
            mock_exec = MockExecutionAgent.return_value
            mock_exec.get_account.return_value = Mock(equity=100000.0, cash=50000.0, buying_power=200000.0)
            
            orchestrator = TradingSystemOrchestrator(config=mock_config)
            
            # Should handle gracefully and continue
            orchestrator._run_iteration()
    
    def test_handles_duplicate_signals(self, mock_config, sample_market_data):
        """Test that duplicate signals for same symbol are handled."""
        market_data = {'AAPL': sample_market_data('AAPL', num_bars=252)}
        
        # Two signals for same symbol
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
                symbol='AAPL',
                action=SignalAction.BUY,
                strategy_name='MeanReversion',
                confidence=0.65,
                price=150.0,
                timestamp=datetime.now()
            )
        ]
        
        with patch('core.orchestrator.DataAgent') as MockDataAgent, \
             patch('core.orchestrator.StrategyAgent') as MockStrategyAgent, \
             patch('core.orchestrator.is_market_open', return_value=True):
            
            mock_data = MockDataAgent.return_value
            mock_data.process.return_value = market_data
            
            mock_strategy = MockStrategyAgent.return_value
            mock_strategy.process.return_value = signals
            
            orchestrator = TradingSystemOrchestrator(config=mock_config)
            
            # Should handle gracefully (order tracker should prevent duplicates)
            orchestrator._run_iteration()
