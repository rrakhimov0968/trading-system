"""Bollinger Bands Reversion strategy with trend filter and ATR-based risk management."""
import pandas as pd
import numpy as np
from core.strategies.base_strategy import BaseStrategy
from core.strategies.indicators import calculate_bollinger_bands, calculate_atr
from models.market_data import MarketData
from models.signal import SignalAction


class BollingerBandsReversion(BaseStrategy):
    """
    Bollinger Bands Reversion strategy (mean reversion) with trend filter.
    
    CRITICAL FIXES:
    - ✅ Trend filter: Only trade if price > SMA200 (eliminates knife-catching)
    - ✅ ATR-based risk management: Volatility-aware stop losses
    - ✅ Mean reversion exit: Exit on middle band touch (not upper band)
    
    Signals:
    - BUY: Price touches or goes below lower Bollinger Band AND price > SMA200 (uptrend filter)
    - SELL: Price touches or goes above middle Bollinger Band (mean reversion exit)
    - HOLD: Otherwise
    
    Configuration:
    - bb_period: Bollinger Band period (default: 20)
    - bb_std: Number of standard deviations (default: 2.0)
    - ma_trend_period: Trend filter moving average period (default: 200)
    - atr_period: ATR period for risk management (default: 14)
    - enable_trend_filter: Enable trend filter (default: True)
    """
    
    def __init__(self, config=None):
        """Initialize strategy with trend filter enabled by default."""
        super().__init__(config)
        # Set minimum bars needed (200 for SMA200 trend filter)
        self.lookback_period = 200
    
    def generate_signal(self, market_data: MarketData) -> SignalAction:
        """
        Generate signal based on Bollinger Bands reversion with trend filter.
        
        Args:
            market_data: MarketData with price bars
        
        Returns:
            SignalAction
        """
        # Need 200+ bars for SMA200 trend filter
        self._validate_data(market_data, min_bars=200)
        df = self._get_dataframe(market_data)
        
        # Calculate indicators
        period = self.config.get('bb_period', 20)
        num_std = self.config.get('bb_std', 2.0)
        ma_trend_period = self.config.get('ma_trend_period', 200)
        enable_trend_filter = self.config.get('enable_trend_filter', True)
        
        # Bollinger Bands
        upper, middle, lower = calculate_bollinger_bands(df['close'], period=period, num_std=num_std)
        
        # Trend filter: SMA200 (NON-NEGOTIABLE for safety)
        if enable_trend_filter:
            ma_trend = df['close'].rolling(window=ma_trend_period).mean()
        else:
            ma_trend = pd.Series(True, index=df.index)  # Disable filter
        
        # ATR for risk management (stored in strategy metadata for backtesting)
        atr_period = self.config.get('atr_period', 14)
        atr = calculate_atr(df['high'], df['low'], df['close'], period=atr_period)
        
        # Store ATR in strategy for backtesting to access
        self._last_atr = atr.iloc[-1] if len(atr) > 0 and pd.notna(atr.iloc[-1]) else None
        
        # Current values
        current_close = df['close'].iloc[-1]
        upper_band = upper.iloc[-1]
        lower_band = lower.iloc[-1]
        middle_band = middle.iloc[-1]
        current_trend_ma = ma_trend.iloc[-1] if enable_trend_filter else current_close
        
        # Check if all indicators are valid
        if not (pd.notna(upper_band) and pd.notna(lower_band) and pd.notna(middle_band)):
            return SignalAction.HOLD
        
        if enable_trend_filter and not pd.notna(current_trend_ma):
            return SignalAction.HOLD
        
        # REGIME FILTER (NON-NEGOTIABLE): Only trade in uptrends
        trend_ok = current_close > current_trend_ma if enable_trend_filter else True
        
        # ENTRIES: Lower band touch + trend filter
        if current_close <= lower_band and trend_ok:
            trend_reason = f" (trend: ${current_close:.2f} > SMA{ma_trend_period} ${current_trend_ma:.2f})" if enable_trend_filter else ""
            self._log_signal(
                market_data.symbol,
                SignalAction.BUY,
                f"Oversold: Price ${current_close:.2f} <= Lower BB ${lower_band:.2f}{trend_reason}"
            )
            return SignalAction.BUY
        
        # EXITS: Middle band touch (mean reversion exit)
        elif current_close >= middle_band:
            self._log_signal(
                market_data.symbol,
                SignalAction.SELL,
                f"Mean reversion exit: Price ${current_close:.2f} >= Middle BB ${middle_band:.2f}"
            )
            return SignalAction.SELL
        
        return SignalAction.HOLD
    
    def get_atr(self) -> float:
        """
        Get the last calculated ATR value for risk management.
        
        Returns:
            ATR value or None if not calculated
        """
        return getattr(self, '_last_atr', None)

