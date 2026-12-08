"""Position Manager - Hard brakes to prevent holding losing positions.

This service monitors open positions and automatically exits when stop-loss
conditions are met. Runs every minute during market hours.
"""
import os
import logging
import pandas as pd
from typing import List, Dict, Any, Optional
from datetime import datetime

from agents.execution_agent import ExecutionAgent
from agents.data_agent import DataAgent
from core.exits import post_entry_rolling_low_exit
from core.strategies.indicators import calculate_atr, calculate_rsi
from models.market_data import MarketData
from models.enums import OrderSide
from models.signal import TradingSignal, SignalAction
from models.audit import ExecutionResult
from utils.exceptions import ExecutionError
from utils.database import DatabaseManager
from config.settings import AppConfig

logger = logging.getLogger(__name__)


class PositionManager:
    """
    Manages open positions with automatic stop-loss enforcement.
    
    This is a "hard brake" system that prevents holding losing positions.
    It runs independently from the main trading pipeline and checks positions
    every minute during market hours.
    
    Stop-Loss Rules:
    1. Hard Stop Loss: Max 5% loss from entry price
    2. ATR-Based Dynamic Stop: Entry Price - (2 * ATR) for initial stop
    3. Trailing Stop (future): Current Price - (3 * ATR) for trailing
    """
    
    def __init__(
        self,
        config: AppConfig,
        execution_agent: ExecutionAgent,
        data_agent: DataAgent,
        database_manager: Optional[DatabaseManager] = None
    ):
        """
        Initialize PositionManager.
        
        Args:
            config: Application configuration
            execution_agent: ExecutionAgent for getting positions and executing orders
            data_agent: DataAgent for fetching market data and calculating ATR
            database_manager: DatabaseManager for querying strategy info (optional, will create if None)
        """
        self.config = config
        self.execution_agent = execution_agent
        self.data_agent = data_agent
        self.db_manager = database_manager or DatabaseManager(config)
        
        # Stop-loss configuration (defaults - strategy-specific overrides)
        self.hard_stop_loss_pct = float(
            os.getenv("POSITION_MANAGER_HARD_STOP_LOSS_PCT", "0.05")  # 5% max loss
        )
        self.atr_period = int(
            os.getenv("POSITION_MANAGER_ATR_PERIOD", "14")  # 14-day ATR
        )
        self.min_bars_for_atr = 30  # Minimum bars needed for ATR calculation
        
        # Strategy-specific ATR multipliers
        # Trend following: wider stops (3x ATR) to ride volatility
        # Mean reversion: tight stops (1.5x ATR) - if it doesn't revert quickly, trade is wrong
        self.strategy_atr_multipliers = {
            "TrendFollowing": float(os.getenv("POSITION_MANAGER_ATR_TREND", "3.0")),  # 3x ATR
            "MeanReversion": float(os.getenv("POSITION_MANAGER_ATR_MEAN_REVERSION", "1.5")),  # 1.5x ATR
            "Breakout": float(os.getenv("POSITION_MANAGER_ATR_BREAKOUT", "2.0")),  # 2x ATR
            "VolatilityBreakout": float(os.getenv("POSITION_MANAGER_ATR_VOL_BREAKOUT", "2.5")),  # 2.5x ATR
            "MomentumRotation": float(os.getenv("POSITION_MANAGER_ATR_MOMENTUM", "2.5")),  # 2.5x ATR
            "RelativeStrength": float(os.getenv("POSITION_MANAGER_ATR_RELATIVE", "2.0")),  # 2x ATR
            "SectorRotation": float(os.getenv("POSITION_MANAGER_ATR_SECTOR", "2.5")),  # 2.5x ATR
            "DualMomentum": float(os.getenv("POSITION_MANAGER_ATR_DUAL", "2.5")),  # 2.5x ATR
            "MovingAverageEnvelope": float(os.getenv("POSITION_MANAGER_ATR_ENVELOPE", "2.0")),  # 2x ATR
            "BollingerBands": float(os.getenv("POSITION_MANAGER_ATR_BOLLINGER", "1.5")),  # 1.5x ATR (mean reversion)
        }
        # Default for unknown strategies
        self.default_atr_multiplier = float(os.getenv("POSITION_MANAGER_ATR_DEFAULT", "2.0"))
        
        logger.info(
            f"PositionManager initialized: "
            f"Hard Stop={self.hard_stop_loss_pct*100}%, "
            f"ATR Multipliers (strategy-specific): {min(self.strategy_atr_multipliers.values())}x-{max(self.strategy_atr_multipliers.values())}x "
            f"(default: {self.default_atr_multiplier}x), "
            f"ATR Period={self.atr_period}"
        )
    
    def check_stops(self) -> Dict[str, Any]:
        """
        Check all open positions and execute stop-loss orders if needed.
        
        This runs every minute during market hours. It's the main entry point
        for position management.
        
        Returns:
            Dictionary with check results:
            {
                "positions_checked": int,
                "stop_orders_placed": int,  # sells that filled, not mere acknowledgments
                "symbols_exited": List[str],
                "errors": List[str]
            }
        """
        results = {
            "positions_checked": 0,
            "stop_orders_placed": 0,
            "symbols_exited": [],
            "errors": []
        }
        
        try:
            # Get all open positions from Alpaca
            alpaca_positions = self.execution_agent.get_positions()
            results["positions_checked"] = len(alpaca_positions)
            
            self.db_manager.reconcile_order_fills(self.execution_agent)
            if not alpaca_positions:
                logger.debug("No open positions to check")
                return results
            
            # Get strategy info from database for each position
            db_positions = self.db_manager.get_open_positions_with_strategy()
            strategy_map = {pos['symbol']: pos for pos in db_positions}
            
            logger.info(f"Checking {len(alpaca_positions)} open position(s) for stop-loss triggers...")
            
            # Check each position
            for alpaca_pos in alpaca_positions:
                try:
                    symbol = alpaca_pos.symbol
                    entry_price = float(alpaca_pos.avg_entry_price)
                    current_price = float(alpaca_pos.current_price)
                    quantity = float(alpaca_pos.qty)
                    if quantity <= 0:
                        logger.warning(
                            f"Skipping {symbol}: qty {quantity} is not a long position this manager can exit"
                        )
                        continue
                    
                    # Get strategy context from database
                    strategy_info = strategy_map.get(symbol, {})
                    strategy_name = strategy_info.get('strategy_name', 'Unknown')
                    
                    # Open broker positions always need stop protection even if they were synced.
                    if strategy_name == 'SYNCED_FROM_ALPACA':
                        strategy_name = 'Unknown'
                    
                    logger.debug(
                        f"Position {symbol} ({strategy_name}): Entry=${entry_price:.2f}, "
                        f"Current=${current_price:.2f}, Qty={quantity}"
                    )
                    
                    # Check strategy-specific exit conditions first (smart exits).
                    # opened_at is the fill, so a low from before the open cannot sell.
                    opened_at = strategy_info.get("opened_at") or strategy_info.get("timestamp")
                    strategy_exit_triggered = self._check_strategy_exit(
                        symbol=symbol,
                        strategy_name=strategy_name,
                        entry_price=entry_price,
                        current_price=current_price,
                        opened_at=opened_at,
                    )
                    
                    if strategy_exit_triggered:
                        reason = strategy_exit_triggered.get('reason', 'Strategy exit condition')
                        logger.warning(
                            f"🎯 STRATEGY EXIT for {symbol} ({strategy_name}): {reason} - "
                            f"Current ${current_price:.2f} (Entry: ${entry_price:.2f})"
                        )
                        
                        exit_success = self._execute_stop_loss(symbol, quantity, current_price, reason=reason)
                        self._note_exit_result(
                            results, symbol, exit_success,
                            f"{symbol}: Failed to execute strategy exit order",
                        )
                        continue
                    
                    # Calculate stop-loss price (hard safety stop)
                    stop_price = self._calculate_stop_price(
                        symbol=symbol,
                        entry_price=entry_price,
                        current_price=current_price,
                        strategy_name=strategy_name
                    )
                    
                    if stop_price is None:
                        logger.warning(f"Could not calculate stop price for {symbol}, skipping")
                        results["errors"].append(f"{symbol}: Could not calculate stop price")
                        continue
                    
                    # The broker stop and this trigger are the same price. A tighter
                    # internal number is not used while Alpaca still rests the original.
                    planned_stop = float(strategy_info.get("stop_loss") or 0)
                    desired_stop = max(stop_price, planned_stop) if planned_stop > 0 else stop_price
                    trigger = self._aligned_stop_price(
                        symbol, quantity, current_price, desired_stop, results["errors"],
                    )
                    if trigger is None:
                        continue
                    stop_price = trigger

                    # Check if hard stop-loss triggered
                    if current_price <= stop_price:
                        logger.warning(
                            f"🛑 HARD STOP LOSS TRIGGERED for {symbol} ({strategy_name}): "
                            f"Current ${current_price:.2f} <= Stop ${stop_price:.2f} "
                            f"(Entry: ${entry_price:.2f}, Loss: {((current_price - entry_price) / entry_price * 100):.2f}%)"
                        )
                        
                        # Execute stop-loss order. A submitted sell is not an exit.
                        exit_success = self._execute_stop_loss(
                            symbol, quantity, current_price,
                            reason=f"Hard stop loss ({strategy_name})"
                        )
                        self._note_exit_result(
                            results, symbol, exit_success,
                            f"{symbol}: Failed to execute stop-loss order",
                        )
                    else:
                        # Position is still safe
                        distance_to_stop = ((current_price - stop_price) / current_price) * 100
                        logger.debug(
                            f"Position {symbol} ({strategy_name}) OK: Current ${current_price:.2f} > "
                            f"Stop ${stop_price:.2f} ({distance_to_stop:.2f}% above stop)"
                        )
                        
                except Exception as e:
                    error_msg = f"Error checking position {alpaca_pos.symbol if hasattr(alpaca_pos, 'symbol') else 'unknown'}: {str(e)}"
                    logger.exception(error_msg)
                    results["errors"].append(error_msg)
            
            if results["stop_orders_placed"] > 0:
                logger.warning(
                    f"PositionManager: {results['stop_orders_placed']} position(s) exited "
                    f"due to stop-loss: {', '.join(results['symbols_exited'])}"
                )
            
            return results
            
        except Exception as e:
            error_msg = f"Error in PositionManager.check_stops: {str(e)}"
            logger.exception(error_msg)
            results["errors"].append(error_msg)
            return results
    
    def _aligned_stop_price(
        self,
        symbol: str,
        quantity: float,
        current_price: float,
        desired_stop: float,
        errors: List[str],
    ) -> Optional[float]:
        """Price the watchdog may act on, matching the stop Alpaca is resting.

        Above ``desired_stop``, the broker stop is moved to that price for the
        filled quantity. If the old stop will not cancel, its price is kept
        and no second sell is sent. At or through ``desired_stop``, that price
        is returned so the guarded exit can run. None means orders could not
        be read, so this cycle does not sell.
        """
        if current_price > desired_stop:
            if not self.execution_agent.ensure_protective_stop(symbol, quantity, desired_stop):
                errors.append(f"{symbol}: Broker stop coverage unconfirmed")
            active = self._active_stop_price(symbol, errors)
            if active is None:
                return None
            if active <= 0:
                # Nothing is resting. A failed place must not disable the hard stop.
                return desired_stop
            if active < desired_stop - 0.005:
                # The tighter price is not at the broker. Do not act on it.
                logger.warning(
                    "%s keeping broker stop %.2f; tighter stop %.2f is not resting",
                    symbol, active, desired_stop,
                )
                return active
            return active
        # Price is through the watchdog stop. The guarded exit cancels a
        # resting stop first and does not send a second sell if it stays up.
        return desired_stop

    def _active_stop_price(self, symbol: str, errors: List[str]) -> Optional[float]:
        """Lowest resting protective price, 0 when none exists, None when unknown."""
        stops = self._read_protective_stops(symbol)
        if stops is None:
            errors.append(f"{symbol}: Broker stop state unknown")
            return None
        prices = []
        for order in stops:
            try:
                price = float(getattr(order, "stop_price", None))
            except (TypeError, ValueError):
                continue
            if price > 0:
                prices.append(price)
        if not prices:
            return 0.0
        return min(prices)

    def _read_protective_stops(self, symbol: str) -> Optional[list]:
        reader = getattr(self.execution_agent, "protective_stops", None)
        if not callable(reader):
            return []
        try:
            stops = reader(symbol)
        except Exception as exc:
            logger.warning("Could not read protective stops for %s: %s", symbol, exc)
            return None
        if stops is None:
            return None
        if isinstance(stops, list):
            return stops
        return []

    def _check_strategy_exit(
        self,
        symbol: str,
        strategy_name: str,
        entry_price: float,
        current_price: float,
        opened_at: Optional[datetime] = None,
    ) -> Optional[Dict[str, str]]:
        """
        Check strategy-specific exit conditions.
        
        Different strategies have different exit logic:
        - TrendFollowing: Exit if price closes below MA200 (trend broken)
        - MeanReversion: Exit if RSI > 70 (target reached) or new low (failure)
        - Breakout: Exit if price falls back into range
        
        Args:
            symbol: Stock symbol
            strategy_name: Strategy name from database
            entry_price: Entry price
            current_price: Current price
            
        Returns:
            Dict with 'reason' if exit triggered, None otherwise
        """
        try:
            market_data = self._daily_history(symbol, max(220, self.min_bars_for_atr + 10))
            
            if not market_data or not market_data.bars or len(market_data.bars) < 30:
                logger.warning(f"Insufficient data for strategy exit check for {symbol}")
                return None
            
            df = market_data.to_dataframe()
            required_cols = ['high', 'low', 'close']
            if not all(col in df.columns for col in required_cols):
                return None
            
            strategy_name_normalized = strategy_name.replace(" ", "").replace("_", "")
            
            # TrendFollowing: Exit if price < MA200
            if strategy_name_normalized in ["TrendFollowing", "MovingAverageCrossover"]:
                if len(df) >= 200:
                    df['MA200'] = df['close'].rolling(window=200).mean()
                    ma200 = df['MA200'].iloc[-1]
                    if pd.notna(ma200) and current_price < ma200:
                        return {"reason": f"Price ${current_price:.2f} below MA200 ${ma200:.2f} - Trend broken"}
            
            # MeanReversion: Exit if RSI > 70 (profit target) or new low (failure)
            elif strategy_name_normalized in ["MeanReversion", "RSIOversoldOverbought", "BollingerBands"]:
                if len(df) >= 30:
                    rsi_series = calculate_rsi(df['close'], period=14)
                    current_rsi = rsi_series.iloc[-1]
                    if pd.notna(current_rsi):
                        if current_rsi > 70:
                            return {"reason": f"RSI {current_rsi:.2f} > 70 - Target reached (mean reversion complete)"}

                        # Intended exit: a low after the open that is more than 4%
                        # under the entry. The original window, which includes
                        # pre-entry prices, is baseline_rolling_20_day_low_exit.
                        window = df.iloc[-20:]
                        recent_low = post_entry_rolling_low_exit(
                            window["low"].tolist(),
                            list(window.index),
                            entry_price,
                            opened_at,
                        )
                        if recent_low is not None:
                            return {
                                "reason": (
                                    f"New low ${recent_low:.2f} (>4% below entry "
                                    f"${entry_price:.2f}) - Mean reversion failing"
                                )
                            }
            
            # Breakout failure needs the channel level from the entry bar.
            # Price sitting inside today's channel is the normal case, so it is
            # not an exit. The hard stop still protects the position.
            
            # Add more strategy-specific exits as needed
            
            return None
            
        except Exception as e:
            logger.warning(f"Error checking strategy exit for {symbol} ({strategy_name}): {str(e)}")
            return None
    
    def _calculate_stop_price(
        self,
        symbol: str,
        entry_price: float,
        current_price: float,
        strategy_name: str = "Unknown"
    ) -> Optional[float]:
        """
        Calculate stop-loss price for a position using strategy-aware logic.
        
        Uses strategy-specific ATR multipliers:
        - Trend Following: 3x ATR (wide stops to ride volatility)
        - Mean Reversion: 1.5x ATR (tight stops - if it doesn't revert quickly, trade is wrong)
        - Other strategies: Configurable defaults
        
        Uses two methods and takes the less aggressive (higher) stop:
        1. Hard stop: entry_price * (1 - hard_stop_loss_pct)
        2. ATR-based stop: entry_price - (strategy_atr_multiplier * ATR)
        
        Args:
            symbol: Stock symbol
            entry_price: Entry price of the position
            current_price: Current market price
            strategy_name: Strategy name for context-aware stop calculation
            
        Returns:
            Stop-loss price or None if calculation fails
        """
        try:
            # Method 1: Hard stop loss (percentage-based)
            hard_stop_price = entry_price * (1 - self.hard_stop_loss_pct)
            
            # Method 2: ATR-based dynamic stop (strategy-aware)
            atr_stop_price = None
            try:
                # Get strategy-specific ATR multiplier
                strategy_name_normalized = strategy_name.replace(" ", "").replace("_", "")
                atr_multiplier = self.strategy_atr_multipliers.get(
                    strategy_name_normalized,
                    self.default_atr_multiplier
                )
                
                market_data = self._daily_history(symbol, self.min_bars_for_atr + 10)
                
                if market_data and market_data.bars and len(market_data.bars) >= self.min_bars_for_atr:
                    df = market_data.to_dataframe()
                    
                    # Ensure we have required columns
                    required_cols = ['high', 'low', 'close']
                    if not all(col in df.columns for col in required_cols):
                        logger.warning(f"Missing required columns for ATR: {df.columns.tolist()}")
                        df = None
                    
                    if df is not None and len(df) >= self.min_bars_for_atr:
                        # Calculate ATR
                        atr_series = calculate_atr(
                            high=df['high'],
                            low=df['low'],
                            close=df['close'],
                            period=self.atr_period
                        )
                        
                        latest_atr = atr_series.iloc[-1]
                        
                        if not pd.isna(latest_atr) and latest_atr > 0:
                            atr_stop_price = entry_price - (atr_multiplier * latest_atr)
                            logger.debug(
                                f"{symbol} ({strategy_name}) ATR stop: Entry ${entry_price:.2f} - "
                                f"({atr_multiplier}x * ${latest_atr:.2f} ATR) = ${atr_stop_price:.2f}"
                            )
                        else:
                            logger.warning(f"Invalid ATR value for {symbol}: {latest_atr}")
                    else:
                        logger.warning(f"Insufficient data for ATR calculation: {len(df)} bars")
                else:
                    logger.warning(f"No market data available for {symbol} ATR calculation")
                    
            except Exception as e:
                logger.warning(f"Could not calculate ATR-based stop for {symbol}: {str(e)}")
            
            # Use the less aggressive (higher) stop price
            # This protects more of the capital
            stop_prices = [hard_stop_price]
            if atr_stop_price is not None:
                stop_prices.append(atr_stop_price)
            
            stop_price = max(stop_prices)
            
            logger.debug(
                f"{symbol} ({strategy_name}) Stop Price Calculation: "
                f"Hard Stop=${hard_stop_price:.2f}, "
                f"ATR Stop={atr_stop_price}, "
                f"Final Stop=${stop_price:.2f}"
            )
            
            return stop_price
            
        except Exception as e:
            logger.exception(f"Error calculating stop price for {symbol}: {str(e)}")
            return None

    def _daily_history(self, symbol: str, limit: int) -> Optional[MarketData]:
        """Daily bars for one symbol. None when the fetch fails, so the caller can fall back."""
        try:
            market_map = self.data_agent.process([symbol], timeframe="1Day", limit=limit)
        except Exception as e:
            logger.warning(f"Could not load daily bars for {symbol}: {e}")
            return None
        if not isinstance(market_map, dict):
            return None
        return market_map.get(symbol)

    def _note_exit_result(
        self,
        results: Dict[str, Any],
        symbol: str,
        exit_success: Optional[bool],
        failure: str,
    ) -> None:
        """Record a fill as an exit. An unfilled sell stays under the watchdog."""
        if exit_success:
            results["stop_orders_placed"] += 1
            results["symbols_exited"].append(symbol)
            logger.info(f"✅ Exit filled for {symbol}")
        elif exit_success is False:
            results["errors"].append(failure)
        else:
            logger.info(
                "Position %s stays under the watchdog until the sell fill is reconciled",
                symbol,
            )

    @staticmethod
    def _submission_filled(result: Dict[str, Any]) -> bool:
        """True only when the broker result is a fill, never for new or accepted."""
        status = str(result.get("status") or "").lower()
        if status != "filled":
            return False
        try:
            filled_qty = float(result.get("filled_qty") or 0)
            fill_price = float(result.get("fill_price") or 0)
        except (TypeError, ValueError):
            return False
        return filled_qty > 0 and fill_price > 0

    @staticmethod
    def _recordable_exit(result: Dict[str, Any]) -> Dict[str, Any]:
        """Keep a new or accepted sell unexecuted until reconcile_order_fills sees a fill."""
        status = str(result.get("status") or "").lower()
        if status not in {"new", "accepted"}:
            return result
        recorded = dict(result)
        recorded["filled_qty"] = 0
        recorded["fill_price"] = None
        return recorded

    def _record_exit(self, symbol: str, quantity: float, price: float, reason: str, result: Dict[str, Any]) -> None:
        if not self.db_manager or not result.get("order_id"):
            return
        try:
            signal = TradingSignal(
                symbol=symbol, action=SignalAction.SELL, strategy_name="PositionManager",
                confidence=1.0, timestamp=datetime.now(), price=price, qty=quantity,
                reasoning=reason, approved=True,
            )
            execution = ExecutionResult(signal=signal, execution_time=datetime.now())
            execution.record_submission(result)
            self.db_manager.log_trade(signal, execution_result=execution)
        except Exception:
            logger.exception("Could not record submitted exit for %s", symbol)

    def _execute_stop_loss(
        self, symbol: str, quantity: int, current_price: float, reason: str = "Stop loss"
    ) -> Optional[bool]:
        """
        Submit a stop-loss or strategy exit (SELL market order).

        A submitted order whose status is ``new`` or ``accepted`` is not an exit.
        The position stays under the watchdog until ``reconcile_order_fills``
        records a fill. When the protective stop will not cancel, this sends
        no market sell and leaves those shares protected.

        Args:
            symbol: Stock symbol
            quantity: Number of shares to sell
            current_price: Current market price (for logging)
            reason: Reason for exit (e.g., "Hard stop loss", "Strategy exit condition")

        Returns:
            True when the broker result is a fill.
            None when the sell is only submitted, already working, or unnecessary.
            False when the exit failed, including a stop that will not cancel.
        """
        try:
            logger.info(
                f"Executing {reason} SELL order: {symbol} x {quantity} shares @ market price"
            )

            result = self.execution_agent.submit_guarded_exit(symbol, quantity)
            if not result:
                logger.info(
                    "No new exit for %s; position stays under the watchdog", symbol
                )
                return None

            if not result.get("order_id"):
                logger.error(f"❌ {reason} order failed for {symbol}: No order ID returned")
                return False

            self._record_exit(
                symbol, quantity, current_price, reason, self._recordable_exit(result)
            )
            if self._submission_filled(result):
                logger.info(
                    f"✅ {reason} filled: {symbol} x {quantity} shares, "
                    f"Order ID: {result.get('order_id')}"
                )
                return True

            status = str(result.get("status") or "").lower()
            if status in {"rejected", "canceled", "expired"}:
                logger.error(f"❌ {reason} order for {symbol} was {status}")
                return False

            logger.info(
                "%s sell for %s is %s, not a fill. Leaving the position under the "
                "watchdog until reconcile_order_fills records a fill.",
                reason,
                symbol,
                status or "unfilled",
            )
            return None

        except ExecutionError as e:
            if "Unresolved exit intent" in str(e):
                logger.info(
                    "Exit for %s is already working; not sending a second sell", symbol
                )
                return None
            # A stop that will not cancel raises before any market sell is sent.
            logger.error(f"Execution error placing stop-loss order for {symbol}: {str(e)}")
            return False
        except Exception as e:
            logger.exception(f"Unexpected error executing stop-loss for {symbol}: {str(e)}")
            return False

