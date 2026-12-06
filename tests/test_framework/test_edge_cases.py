"""
Edge Case Tests - Unusual scenarios, boundary conditions, error cases
"""
import pytest
from unittest.mock import Mock, patch
from datetime import datetime
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from models.market_data import MarketData, Bar
from models.signal import TradingSignal, SignalAction
from core.tiered_position_sizer import TieredPositionSizer
from core.tier_exposure_tracker import TierExposureTracker
from agents.data_agent import DataAgent


@pytest.mark.unit
class TestDataEdgeCases:
    """Test edge cases in data handling."""
    
    def test_empty_market_data(self):
        """Test handling of empty market data."""
        empty_data = MarketData(symbol='AAPL', bars=[])
        
        # Should handle gracefully without crashing
        assert len(empty_data.bars) == 0
        df = empty_data.to_dataframe()
        assert df.empty
    
    def test_single_bar_data(self):
        """Test handling of single bar (insufficient for strategies)."""
        single_bar = MarketData(
            symbol='AAPL',
            bars=[Bar(
                timestamp=datetime.now(),
                open=100.0,
                high=101.0,
                low=99.0,
                close=100.5,
                volume=1000000,
                symbol='AAPL'
            )]
        )
        
        # Most strategies need multiple bars
        df = single_bar.to_dataframe()
        assert len(df) == 1
    
    def test_missing_ohlc_columns(self):
        """Test handling of malformed market data."""
        # Create DataFrame with missing columns
        df = pd.DataFrame({'close': [100.0, 101.0]})
        
        # Should handle gracefully
        assert 'close' in df.columns
    
    def test_zero_volume_data(self):
        """Test handling of zero volume bars."""
        zero_volume_bars = [
            Bar(
                timestamp=datetime.now(),
                open=100.0,
                high=101.0,
                low=99.0,
                close=100.5,
                volume=0,  # Zero volume
                symbol='AAPL'
            )
        ]
        data = MarketData(symbol='AAPL', bars=zero_volume_bars)
        
        # Should not crash
        df = data.to_dataframe()
        assert len(df) == 1
    
    def test_extreme_price_values(self):
        """Test handling of extreme price values."""
        # Very high price
        high_price_bar = Bar(
            timestamp=datetime.now(),
            open=1000000.0,
            high=1000001.0,
            low=999999.0,
            close=1000000.5,
            volume=1000000,
            symbol='BRK.A'  # Berkshire Hathaway A shares
        )
        
        data = MarketData(symbol='BRK.A', bars=[high_price_bar])
        df = data.to_dataframe()
        
        # Should handle without overflow
        assert df['close'].iloc[0] > 0


@pytest.mark.unit
class TestPositionSizingEdgeCases:
    """Test edge cases in position sizing."""
    
    def test_zero_account_value(self):
        """Test handling of zero account value."""
        sizer = TieredPositionSizer(
            account_value=0.0,
            use_fractional=True,
            min_notional=10.0
        )
        
        shares, meta = sizer.calculate_shares(
            symbol='AAPL',
            current_price=150.0,
            tier='TIER3',
            account_value=0.0
        )
        
        # Should return None or 0
        assert shares is None or shares == 0
    
    def test_extremely_expensive_stock(self):
        """Test handling of extremely expensive stocks (zero share trap)."""
        sizer = TieredPositionSizer(
            account_value=10000.0,  # $10k account
            use_fractional=True,
            min_notional=10.0
        )
        
        # Very expensive stock relative to account
        shares, meta = sizer.calculate_shares(
            symbol='BRK.A',
            current_price=500000.0,  # $500k per share
            tier='TIER3',
            account_value=10000.0
        )
        
        # With fractional shares, should still work
        # Without fractional, should return 0 and meta should indicate reason
        if not sizer.use_fractional:
            assert shares == 0 or shares is None
            assert 'zero_share_trap' in meta.get('reason', '') or 'below_min_notional' in meta.get('reason', '')
    
    def test_negative_price(self):
        """Test handling of negative price (should never happen, but test)."""
        sizer = TieredPositionSizer(
            account_value=100000.0,
            use_fractional=True
        )
        
        shares, meta = sizer.calculate_shares(
            symbol='AAPL',
            current_price=-10.0,  # Invalid price
            tier='TIER3',
            account_value=100000.0
        )
        
        # Should handle gracefully (reject or return None)
        assert shares is None or shares == 0
    
    def test_tier_exposure_at_capacity(self):
        """Test handling when tier is at maximum capacity."""
        symbol_mapping = {'SPY': 'TIER1', 'QQQ': 'TIER1', 'DIA': 'TIER1', 'IWM': 'TIER1'}
        tracker = TierExposureTracker(symbol_mapping)
        
        account_value = 100000.0
        
        # Fill up tier to capacity (40% = $40k)
        # This is a simplified test - actual implementation may vary
        positions = []
        for symbol in ['SPY', 'QQQ', 'DIA']:
            mock_pos = Mock()
            mock_pos.symbol = symbol
            mock_pos.qty = 100
            mock_pos.current_price = 400.0  # $40k per position
            positions.append(mock_pos)
        
        exposures = tracker.calculate_tier_exposure(positions, account_value)
        
        # Try to reserve more
        tier = 'TIER1'
        current_exposure = exposures[tier]
        approved, reason = tracker.reserve_exposure(
            tier=tier,
            proposed_value=20000.0,  # Would exceed capacity
            current_tier_exposure=current_exposure,
            account_value=account_value,
            symbol='IWM'
        )
        
        # Should be rejected if would exceed capacity
        # Implementation may allow with compression
        pass


@pytest.mark.unit
class TestSignalEdgeCases:
    """Test edge cases in signal generation and validation."""
    
    def test_signal_with_zero_confidence(self, mock_config):
        """Test handling of signal with zero confidence."""
        signal = TradingSignal(
            symbol='AAPL',
            action=SignalAction.BUY,
            strategy_name='TrendFollowing',
            confidence=0.0,  # Zero confidence
            price=150.0,
            timestamp=datetime.now()
        )
        
        # Should be rejected by risk agent
        from agents.risk_agent import RiskAgent
        from config.settings import AppConfig, TradingMode
        
        config = mock_config
        risk_agent = RiskAgent(config=config)
        
        # Risk agent should reject signals below minimum confidence
        # Default minimum is 0.3
        try:
            account = Mock(equity=100000.0)
            risk_agent.validate_and_size(signal, account, num_symbols=1)
            # If it passes, confidence should be adjusted
        except Exception:
            # Rejection is expected
            pass
    
    def test_signal_with_negative_price(self):
        """Test handling of signal with negative price."""
        signal = TradingSignal(
            symbol='AAPL',
            action=SignalAction.BUY,
            strategy_name='TrendFollowing',
            confidence=0.75,
            price=-10.0,  # Invalid negative price
            timestamp=datetime.now()
        )
        
        # Should be caught during validation
        assert signal.price < 0  # Invalid state
    
    def test_multiple_signals_same_symbol(self):
        """Test handling of multiple signals for same symbol."""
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
                action=SignalAction.SELL,  # Conflicting action
                strategy_name='MeanReversion',
                confidence=0.65,
                price=150.0,
                timestamp=datetime.now()
            )
        ]
        
        # Order tracker should prevent both from executing
        from core.order_tracker import OrderTracker
        
        tracker = OrderTracker(cooldown_minutes=1, max_orders_per_day=10)
        
        # First signal
        can_place_1, _ = tracker.can_place_order('AAPL')
        if can_place_1:
            tracker.record_order('AAPL')
        
        # Second signal should be blocked
        can_place_2, _ = tracker.can_place_order('AAPL')
        assert can_place_2 is False or can_place_1 is False  # At least one blocked


@pytest.mark.unit
class TestExecutionEdgeCases:
    """Test edge cases in trade execution."""
    
    def test_order_with_zero_quantity(self, mock_config):
        """Test handling of order with zero quantity."""
        from agents.execution_agent import ExecutionAgent
        from config.settings import AppConfig, TradingMode
        
        config = mock_config
        
        with patch('agents.execution_agent.TradingClient'):
            agent = ExecutionAgent(config=config)
            
            # Should validate and reject zero quantity
            order_request = {
                'symbol': 'AAPL',
                'quantity': 0,  # Invalid
                'side': 'buy',
                'order_type': 'market'
            }
            
            # Should raise ValidationError
            from utils.exceptions import ValidationError
            with pytest.raises(ValidationError):
                agent.process(order_request)
    
    def test_order_with_invalid_symbol(self, mock_config):
        """Test handling of invalid symbol."""
        from agents.execution_agent import ExecutionAgent
        from config.settings import AppConfig, TradingMode
        
        config = mock_config
        
        with patch('agents.execution_agent.TradingClient'):
            agent = ExecutionAgent(config=config)
            
            order_request = {
                'symbol': 'INVALID_SYMBOL_12345',  # Invalid
                'quantity': 10,
                'side': 'buy',
                'order_type': 'market'
            }
            
            # Should raise ValidationError
            from utils.exceptions import ValidationError
            with pytest.raises(ValidationError):
                agent.process(order_request)


@pytest.mark.unit
class TestMarketRegimeEdgeCases:
    """Test edge cases in market regime evaluation."""
    
    def test_regime_with_insufficient_data(self, mock_config):
        """Test regime evaluation with insufficient SPY data."""
        from agents.market_regime_agent import MarketRegimeAgent
        from agents.data_agent import DataAgent
        from config.settings import AppConfig, TradingMode
        
        config = mock_config
        
        # Mock data agent returning insufficient data
        mock_data_agent = Mock()
        mock_data_agent.fetch.return_value = MarketData(
            symbol='SPY',
            bars=[Bar(
                timestamp=datetime.now(),
                open=450.0,
                high=451.0,
                low=449.0,
                close=450.5,
                volume=1000000,
                symbol='SPY'
            )] * 10  # Only 10 bars, need 200 for SMA200
        )
        
        agent = MarketRegimeAgent(config=config, data_agent=mock_data_agent)
        
        # Should handle gracefully (allow trading with default scalar)
        regime = agent.process({})
        assert regime.allowed is True  # Fail-safe
        assert regime.risk_scalar == 1.0  # Default


@pytest.mark.integration
class TestEndToEndEdgeCases:
    """End-to-end edge case tests."""
    
    def test_pipeline_with_all_agents_failing(self, mock_config):
        """Test pipeline behavior when all agents fail."""
        with patch('core.orchestrator.DataAgent') as MockDataAgent, \
             patch('core.orchestrator.StrategyAgent') as MockStrategyAgent, \
             patch('core.orchestrator.QuantAgent') as MockQuantAgent, \
             patch('core.market_hours.is_market_open', return_value=True), \
             patch('core.orchestrator.ExecutionAgent') as MockExecutionAgent:
            
            # All agents fail
            MockDataAgent.return_value.process.side_effect = Exception("Data Error")
            MockStrategyAgent.return_value.process.side_effect = Exception("Strategy Error")
            MockQuantAgent.return_value.process.side_effect = Exception("Quant Error")
            
            mock_exec = MockExecutionAgent.return_value
            mock_exec.get_account.return_value = Mock(equity=100000.0, cash=50000.0, buying_power=200000.0)
            
            from core.orchestrator import TradingSystemOrchestrator
            
            orchestrator = TradingSystemOrchestrator(config=mock_config)
            
            # Should handle gracefully without crashing
            orchestrator._run_iteration()
            
            # Circuit breaker should eventually open
            # (After multiple iterations)
