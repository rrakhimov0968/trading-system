"""Orchestration loop for running the trading system."""
import os
import time
import signal
import sys
from datetime import datetime
from typing import Optional, Dict, Any
import logging

from config.settings import AppConfig
from agents.data_agent import DataAgent
from agents.execution_agent import ExecutionAgent
from agents.strategy_agent import StrategyAgent
from agents.quant_agent import QuantAgent
from agents.risk_agent import RiskAgent
from agents.audit_agent import AuditAgent
from models.audit import IterationSummary, ExecutionResult
from models.signal import SignalAction
from utils.exceptions import TradingSystemError
from utils.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from core.market_hours import is_market_open, get_market_status_message
from core.position_manager import PositionManager
from core.orchestrator_integration import (
    initialize_tier_tracker,
    initialize_signal_validator,
    initialize_tiered_sizer,
    load_focus_symbols,
    load_symbol_tier_mapping
)
from agents.market_regime_agent import MarketRegimeAgent
from core.market_regime import MarketRegime
from pathlib import Path
import json

logger = logging.getLogger(__name__)


class TradingSystemOrchestrator:
    """
    Orchestrates the trading system agents in a continuous loop.
    
    Flow:
    1. DataAgent fetches market data ✅
    2. Strategy Agent evaluates data and generates signals ✅
    3. Quant Agent validates signals and adjusts confidence ✅
    4. Risk Agent validates trades and calculates position sizing ✅
    5. Execution Agent executes approved trades ✅
    6. Audit Agent logs and reports ✅
    """
    
    def __init__(self, config: AppConfig):
        """
        Initialize the orchestrator.
        
        Args:
            config: Application configuration
        """
        self.config = config
        self.running = False
        self.iteration = 0
        
        # Memory management for signals history (prevent unbounded growth)
        self.all_signals: list = []
        self.MAX_SIGNALS_STORED = 1000  # Keep only last 1000 signals
        
        # Circuit breaker for system protection
        circuit_config = CircuitBreakerConfig(
            max_failures=int(os.getenv("CIRCUIT_BREAKER_MAX_FAILURES", "5")),
            timeout_seconds=int(os.getenv("CIRCUIT_BREAKER_TIMEOUT", "300")),
            data_quality_threshold=float(os.getenv("CIRCUIT_BREAKER_DATA_QUALITY_THRESHOLD", "0.8")),
            equity_drop_threshold=float(os.getenv("CIRCUIT_BREAKER_EQUITY_DROP_THRESHOLD", "0.10"))
        )
        self.circuit_breaker = CircuitBreaker(config=circuit_config)
        
        # Monitoring metrics
        self.monitoring_metrics = {
            "llm_success_count": 0,
            "llm_failure_count": 0,
            "total_iterations": 0,
            "successful_iterations": 0,
            "failed_iterations": 0,
            "recent_signals": [],
            "recent_equity_values": []
        }
        
        # Initialize order tracker to prevent duplicate orders
        from core.order_tracker import OrderTracker
        self.order_tracker = OrderTracker(
            cooldown_minutes=1440,
            max_orders_per_day=int(os.getenv("MAX_ORDERS_PER_DAY", "10")),
        )
        from core.signal_schedule import SignalSchedule
        self.signal_schedule = SignalSchedule()
        
        # Initialize agents
        logger.info("Initializing agents...")
        try:
            self.data_agent = DataAgent(config=config)
            self.strategy_agent = StrategyAgent(config=config)
            self.quant_agent = QuantAgent(config=config)
            self.risk_agent = RiskAgent(config=config)
            self.execution_agent = ExecutionAgent(config=config)
            self.audit_agent = AuditAgent(config=config)
            
            # Initialize database manager for position context
            from utils.database import DatabaseManager
            db_manager = DatabaseManager(config=config)
            
            # Initialize PositionManager for stop-loss management
            self.position_manager = PositionManager(
                config=config,
                execution_agent=self.execution_agent,
                data_agent=self.data_agent,
                database_manager=db_manager
            )
            
            # Initialize tier exposure tracker (if tiered allocation enabled)
            self.tier_tracker = None
            if config.enable_tiered_allocation:
                try:
                    self.tier_tracker = initialize_tier_tracker(config)
                except Exception as e:
                    logger.warning(f"Failed to initialize tier tracker: {e}")
            
            # Initialize signal validator (if scanner enabled)
            self.signal_validator = None
            if config.use_scanner:
                try:
                    self.signal_validator = initialize_signal_validator(config)
                except Exception as e:
                    logger.warning(f"Failed to initialize signal validator: {e}")
            
            # Tiered position sizer will be initialized after account value is known
            self.tiered_sizer = None
            
            # Store symbol tier mapping for quick lookup
            self.symbol_tier_mapping = load_symbol_tier_mapping(config)
            
            # Initialize market regime agent (if enabled)
            self.market_regime_agent = None
            if config.enable_regime_filter:
                self.market_regime_agent = MarketRegimeAgent(
                    config=config,
                    data_agent=self.data_agent
                )
                mode_str = "strict (hard gate)" if config.strict_regime else "soft (scalar)"
                logger.info(f"✅ Market regime agent initialized: {config.regime_benchmark} > SMA{config.regime_sma_period} ({mode_str} mode)")
            
            logger.info("All agents and PositionManager initialized successfully")
        except Exception as e:
            logger.exception("Failed to initialize agents")
            raise TradingSystemError(
                f"Failed to initialize orchestrator: {str(e)}"
            ) from e
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully."""
        logger.info(f"Received signal {signum}, initiating graceful shutdown...")
        self.stop()
    
    def start(self) -> None:
        """Start the orchestration loop."""
        logger.info("=" * 60)
        logger.info("Trading System Orchestrator Starting")
        logger.info(f"Mode: {self.config.trading_mode.value}")
        logger.info(f"Symbols: {', '.join(self.config.symbols)}")
        logger.info(f"Loop interval: {self.config.loop_interval_seconds} seconds")
        logger.info("=" * 60)
        
        # Health check all agents
        if not self._health_check_all():
            logger.error("Health checks failed, exiting")
            sys.exit(1)
        
        self.running = True
        logger.info("Orchestrator started, entering main loop...")
        
        try:
            while self.running:
                # Check market hours - if closed, sleep longer
                if not is_market_open():
                    status_msg = get_market_status_message()
                    logger.info(f"Market is closed. {status_msg}")
                    logger.info("Sleeping for 5 minutes until next check...")
                    # Sleep 5 minutes instead of 60 seconds when market is closed
                    time.sleep(300)
                    continue
                
                # Check positions for stop-loss triggers (runs every iteration)
                # This is the "hard brake" to prevent holding losing positions
                try:
                    stop_results = self.position_manager.check_stops()
                    if stop_results.get("stop_orders_placed", 0) > 0:
                        logger.warning(
                            f"PositionManager exited {stop_results['stop_orders_placed']} position(s): "
                            f"{', '.join(stop_results.get('symbols_exited', []))}"
                        )
                except Exception as e:
                    logger.exception(f"Error in PositionManager.check_stops: {str(e)}")
                    # Don't stop the main loop if position manager fails
                
                self._run_iteration()
                
                if self.running:  # Check again in case stop() was called
                    time.sleep(self.config.loop_interval_seconds)
        
        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received")
            self.stop()
        except Exception as e:
            logger.exception("Unexpected error in orchestrator loop")
            self.stop()
            raise
    
    def stop(self) -> None:
        """Stop the orchestration loop."""
        if not self.running:
            return
        
        logger.info("Stopping orchestrator...")
        self.running = False
        
        # Finalize any pending operations
        logger.info(f"Orchestrator stopped after {self.iteration} iterations")
    
    def _health_check_all(self) -> bool:
        """Perform health checks on all agents."""
        logger.info("Performing health checks...")
        
        checks = {
            "DataAgent": self.data_agent.health_check(),
            "StrategyAgent": self.strategy_agent.health_check(),
            "QuantAgent": self.quant_agent.health_check(),
            "RiskAgent": self.risk_agent.health_check(),
            "ExecutionAgent": self.execution_agent.health_check(),
            "AuditAgent": self.audit_agent.health_check(),
        }
        
        all_healthy = True
        for agent_name, health in checks.items():
            status = health.get("status", "unknown")
            if status == "healthy":
                logger.info(f"✓ {agent_name}: {status}")
            else:
                logger.error(f"✗ {agent_name}: {status} - {health.get('error', 'Unknown error')}")
                all_healthy = False
        
        return all_healthy
    
    def _cleanup_old_signals(self) -> None:
        """Prevent memory buildup by removing old signals."""
        if len(self.all_signals) > self.MAX_SIGNALS_STORED:
            # Remove oldest 10% or enough to get under limit
            remove_count = max(
                len(self.all_signals) - self.MAX_SIGNALS_STORED,
                len(self.all_signals) // 10
            )
            self.all_signals = self.all_signals[remove_count:]
            logger.debug(
                f"Cleaned up {remove_count} old signals "
                f"(kept {len(self.all_signals)}/{self.MAX_SIGNALS_STORED} max)"
            )
    
    def check_emergency_stop(self) -> bool:
        """
        Check if emergency stop file exists.
        
        Returns:
            True if emergency stop is active, False otherwise
        """
        stop_file = Path("EMERGENCY_STOP")
        
        if stop_file.exists():
            logger.error(
                "🚨 EMERGENCY STOP ACTIVE - NOT PLACING ANY ORDERS! "
                "Remove EMERGENCY_STOP file to resume trading."
            )
            return True
        
        return False
    
    def validate_account_health(self, account) -> bool:
        """
        Validate account is in good state before trading.
        
        Args:
            account: Account object from broker
        
        Returns:
            True if account is healthy, False otherwise
        """
        try:
            equity = float(account.equity) if hasattr(account, 'equity') else 0.0
            cash = float(account.cash) if hasattr(account, 'cash') else 0.0
            buying_power = float(account.buying_power) if hasattr(account, 'buying_power') else 0.0

            if equity <= 0:
                logger.error(f"🚫 ACCOUNT EQUITY IS NOT POSITIVE (${equity:,.2f}) - STOPPING TRADING")
                return False

            # Check 1: Equity hasn't dropped more than 20% from initial
            initial_equity = float(os.getenv("INITIAL_ACCOUNT_EQUITY", "100000"))
            if initial_equity > 0:
                current_drawdown = (initial_equity - equity) / initial_equity
                
                if current_drawdown > 0.20:
                    logger.error(
                        f"🚫 ACCOUNT DRAWDOWN TOO HIGH: {current_drawdown:.1%} "
                        f"(Equity: ${equity:,.0f} vs Initial: ${initial_equity:,.0f})"
                    )
                    return False
            
            # Check 2: Have enough cash for at least 1 position
            min_cash_needed = equity * 0.15 if equity > 0 else 0.0  # Need at least 15% in cash
            if cash < min_cash_needed:
                logger.warning(
                    f"⚠️  LOW CASH: ${cash:,.0f} < ${min_cash_needed:,.0f} "
                    f"(15% of equity)"
                )
                # Don't block, just warn
            
            # Check 3: Not on margin call
            if buying_power < 0:
                logger.error("🚫 NEGATIVE BUYING POWER - MARGIN CALL RISK!")
                return False
            
            logger.info(
                f"✅ Account Health: Equity=${equity:,.0f}, Cash=${cash:,.0f}, "
                f"Buying Power=${buying_power:,.0f}"
            )
            return True
            
        except Exception as e:
            logger.error(f"Error validating account health: {e}", exc_info=True)
            return False
    
    def reconcile_positions(self) -> None:
        """
        Verify system's understanding of positions matches broker.
        Run this once per iteration to detect manual closes/opens.
        """
        logger.info("🔍 Reconciling positions with broker...")
        
        try:
            # Get positions from broker
            alpaca_positions = self.execution_agent.get_positions()
            alpaca_symbols = {pos.symbol for pos in alpaca_positions}
            
            # Get positions from order tracker (symbols we've placed orders for)
            tracked_symbols = set(self.order_tracker.last_order_time.keys())
            try:
                open_orders = self.execution_agent.get_open_orders()
                working_symbols = {order.symbol for order in open_orders}
            except Exception as order_error:
                logger.error(
                    f"Could not read open orders during reconciliation: {order_error}. "
                    "Leaving cooldowns in place."
                )
                working_symbols = set(tracked_symbols)
            
            # An accepted order that has not filled yet is still working.
            missing_in_alpaca = tracked_symbols - alpaca_symbols - working_symbols
            missing_in_tracker = alpaca_symbols - tracked_symbols
            
            if missing_in_alpaca:
                logger.warning(
                    f"⚠️  Tracked positions not in broker: {missing_in_alpaca} "
                    f"(May have been manually closed)"
                )
                # Clear from tracker
                for symbol in missing_in_alpaca:
                    self.order_tracker.clear_tracking(symbol)
            
            if missing_in_tracker:
                logger.warning(
                    f"⚠️  Broker positions not tracked: {missing_in_tracker} "
                    f"(May have been manually opened)"
                )
                # Track for the cooldown only. A position that already exists is
                # not an order placed today and must not use up the daily cap.
                for symbol in missing_in_tracker:
                    self.order_tracker.track_position(symbol)
            
            # Log position values
            total_position_value = sum(
                float(pos.qty) * float(pos.current_price)
                for pos in alpaca_positions
                if hasattr(pos, 'qty') and hasattr(pos, 'current_price')
            )
            
            account = self.execution_agent.get_account()
            equity = float(account.equity) if account and hasattr(account, 'equity') else 0.0
            position_pct = (total_position_value / equity * 100) if equity > 0 else 0
            
            logger.info(
                f"✅ Positions reconciled: {len(alpaca_positions)} positions, "
                f"${total_position_value:,.0f} ({position_pct:.1f}% of equity)"
            )
            
        except Exception as e:
            logger.error(f"Error reconciling positions: {e}", exc_info=True)
    
    def _run_iteration(self) -> None:
        """Run a single iteration of the trading loop."""
        # Check circuit breaker before starting iteration
        if self.circuit_breaker.is_open():
            logger.error(
                f"CIRCUIT BREAKER IS OPEN - Skipping iteration {self.iteration + 1}. "
                f"Reason: {self.circuit_breaker.get_metrics()}"
            )
            return
        
        self.iteration += 1
        self.monitoring_metrics["total_iterations"] += 1
        iteration_start = datetime.now()
        
        logger.info("-" * 60)
        logger.info(f"Iteration {self.iteration} started at {iteration_start.isoformat()}")
        logger.info("-" * 60)
        
        # Check emergency stop first
        if self.check_emergency_stop():
            logger.error("🚨 EMERGENCY STOP ACTIVE - Skipping iteration")
            return
        
        # Reconcile positions with broker (once per iteration)
        self.reconcile_positions()
        
        # Validate account health before proceeding
        try:
            account = self.execution_agent.get_account()
            if not self.validate_account_health(account):
                logger.error("🚫 Account health check failed - STOPPING TRADING")
                self.monitoring_metrics["failed_iterations"] += 1
                return
        except Exception as e:
            logger.error(f"Failed to validate account health: {e}", exc_info=True)
            self.monitoring_metrics["failed_iterations"] += 1
            return
        
        # Check if market is open before running full pipeline
        if not is_market_open():
            status_msg = get_market_status_message()
            logger.info(f"Market is closed. {status_msg}")
            logger.info("Skipping iteration until market opens")
            return
        
        try:
            # Step 1: Fetch market data
            logger.info("Step 1: Fetching market data...")
            try:
                # Use focus symbols (scanner-driven or all configured)
                symbols_to_fetch = load_focus_symbols(self.config)
                
                market_data = self.data_agent.process(
                    symbols=symbols_to_fetch,
                    timeframe="1Day",
                    limit=252  # 1 year of trading days (252) to satisfy strategies that need 200+ bars
                )
            except Exception as e:
                logger.error(f"DataAgent failed: {e}", exc_info=True)
                logger.warning("Skipping iteration due to data fetch failure")
                self.monitoring_metrics["failed_iterations"] += 1
                # Record as data quality failure
                self.circuit_breaker.record_data_quality(0.0)
                return
            
            if not market_data:
                logger.warning("No market data received, skipping iteration")
                self.monitoring_metrics["failed_iterations"] += 1
                self.circuit_breaker.record_data_quality(0.0)
                return
            
            # Calculate data quality score (simple heuristic: % of symbols with data)
            expected_symbols = len(symbols_to_fetch)
            received_symbols = len(market_data)
            data_quality = received_symbols / expected_symbols if expected_symbols > 0 else 0.0
            self.circuit_breaker.record_data_quality(data_quality)
            
            logger.info(f"Fetched data for {len(market_data)} symbols")
            
            # Log summary of fetched data
            for symbol, data in market_data.items():
                if data.bars:
                    latest_bar = data.bars[-1]
                    logger.info(
                        f"  {symbol}: {len(data.bars)} bars, "
                        f"latest close=${latest_bar.close:.2f}, volume={latest_bar.volume:,}"
                    )
            
            # Initialize variables for iteration summary
            signals = []
            execution_results = []
            executed_count = 0
            
            # Cleanup old signals to prevent memory buildup
            self._cleanup_old_signals()
            
            # MARKET REGIME CHECK (system-level protection) - BEFORE signal generation
            current_regime: Optional[MarketRegime] = None
            if self.market_regime_agent:
                try:
                    current_regime = self.market_regime_agent.process(market_data)
                    logger.info(
                        "Market regime evaluated",
                        extra={
                            "allowed": current_regime.allowed,
                            "risk_scalar": current_regime.risk_scalar,
                            "reason": current_regime.reason
                        }
                    )
                    
                    if not current_regime.allowed:
                        logger.warning(f"🚫 MARKET REGIME: {current_regime.reason}")
                        logger.warning("Trading halted due to market regime (strict mode enabled)")
                        signals = []
                        logger.info("Step 2: Skipped signal generation (regime agent blocked trading)")
                    else:
                        logger.info(f"✅ MARKET REGIME: {current_regime.reason}")
                        # Continue with normal flow - regime_scalar will be applied during position sizing
                except Exception as e:
                    logger.error(f"Market regime evaluation failed: {e}", exc_info=True)
                    logger.warning("Allowing trading despite regime evaluation error")
                    current_regime = MarketRegime(allowed=True, risk_scalar=1.0, reason="Evaluation_error")
            else:
                current_regime = MarketRegime(allowed=True, risk_scalar=1.0, reason="Regime_filter_disabled")
            
            # Step 2: Strategy Agent evaluates data and generates signals
            if current_regime and not current_regime.allowed:
                # Already set signals = [] above, skip to end of iteration
                pass
            else:
                logger.info("Step 2: Evaluating market data and generating signals...")
                try:
                    signals = self.strategy_agent.process(market_data)
                    # Record LLM success (StrategyAgent uses LLM)
                    self.circuit_breaker.record_llm_success()
                    self.monitoring_metrics["llm_success_count"] += 1
                except Exception as e:
                    logger.error(f"StrategyAgent failed: {e}", exc_info=True)
                    logger.warning("Continuing iteration with empty signals due to StrategyAgent failure")
                    signals = []
                    # Record LLM failure
                    self.circuit_breaker.record_llm_failure()
                    self.monitoring_metrics["llm_failure_count"] += 1
                    
                    # Check circuit breaker after LLM failure
                    if self.circuit_breaker.is_open():
                        logger.error("Circuit breaker opened due to LLM failures - stopping iteration")
                        return
            
            if signals:
                logger.info(f"Generated {len(signals)} trading signals")
                for signal in signals:
                    logger.info(
                        f"  {signal.symbol}: {signal.action.value} using {signal.strategy_name} "
                        f"(confidence: {signal.confidence:.2f}, price: ${signal.price:.2f})"
                    )
            else:
                logger.info("No signals generated")
            
            # Step 3: Quant Agent validates signals and adjusts confidence
            if signals:
                logger.info("Step 3: Validating signals with quantitative analysis...")
                try:
                    validated_signals = self.quant_agent.process(signals, market_data)
                    
                    # Log confidence adjustments
                    for original, validated in zip(signals, validated_signals):
                        if original.confidence != validated.confidence:
                            logger.info(
                                f"  {validated.symbol}: Confidence adjusted "
                                f"{original.confidence:.2f} → {validated.confidence:.2f}"
                            )
                    
                    signals = validated_signals
                    logger.info(f"Quantitative validation completed: {len(signals)} signals validated")
                except Exception as e:
                    logger.error(f"QuantAgent failed: {e}. Refusing to execute unvalidated signals.", exc_info=True)
                    signals = []
            
            # Step 4: Risk Agent validates trades and calculates position sizing
            if signals:
                logger.info("Step 4: Risk validation and position sizing...")
                try:
                    approved_signals = self.risk_agent.process(signals, execution_agent=self.execution_agent)
                    
                    # Log approved vs rejected
                    approved = [s for s in approved_signals if s.approved]
                    rejected = [s for s in approved_signals if not s.approved]
                    
                    if approved:
                        logger.info(f"Approved {len(approved)} signals with position sizing:")
                        for signal in approved:
                            logger.info(
                                f"  {signal.symbol}: {signal.action.value} {signal.qty} shares, "
                                f"risk=${signal.risk_amount:.2f}, stop_loss=${signal.stop_loss:.2f if signal.stop_loss else 'N/A'}"
                            )
                    
                    if rejected:
                        logger.warning(f"Rejected {len(rejected)} signals due to risk violations")
                        for signal in rejected:
                            logger.warning(f"  {signal.symbol}: Risk check failed")
                    
                    # Filter to only approved signals
                    signals = [s for s in approved_signals if s.approved]
                    logger.info(f"Risk validation completed: {len(signals)} approved, {len(rejected)} rejected")
                except Exception as e:
                    logger.error(f"RiskAgent failed: {e}", exc_info=True)
                    logger.error("Refusing to execute: risk checks did not finish")
                    signals = []
            
            # Check account equity before execution (circuit breaker protection)
            try:
                account = self.execution_agent.get_account()
                if account and hasattr(account, 'equity'):
                    current_equity = float(account.equity)
                    self.circuit_breaker.check_equity_drop(current_equity)
                    # Track equity for monitoring
                    self.monitoring_metrics["recent_equity_values"].append({
                        "timestamp": datetime.now(),
                        "equity": current_equity
                    })
                    # Keep only last 100 equity values
                    if len(self.monitoring_metrics["recent_equity_values"]) > 100:
                        self.monitoring_metrics["recent_equity_values"] = \
                            self.monitoring_metrics["recent_equity_values"][-100:]
                    
                    if self.circuit_breaker.is_open():
                        logger.error("Circuit breaker opened due to equity drop - stopping execution")
                        signals = []  # Prevent execution
            except Exception as e:
                logger.error(f"Failed to check account equity: {e}. Refusing to trade this iteration.")
                signals = []
            
            # Step 5: Execution Agent executes approved trades
            if signals:
                logger.info("Step 5: Executing approved trades...")
                
                # CRITICAL: Get current positions to prevent duplicate orders
                try:
                    current_positions = self.execution_agent.get_positions()
                    position_symbols = {pos.symbol for pos in current_positions}
                    # Map broker-reported position quantities for SELL clamping (prevents 40310000 insufficient qty)
                    position_qty_by_symbol = {}
                    for pos in current_positions:
                        try:
                            position_qty_by_symbol[pos.symbol] = float(getattr(pos, "qty", 0) or 0)
                        except Exception:
                            position_qty_by_symbol[pos.symbol] = 0.0
                    logger.info(f"Current open positions: {', '.join(position_symbols) if position_symbols else 'None'}")
                except Exception as e:
                    logger.error(
                        f"Failed to fetch positions: {e}. Refusing to trade this iteration."
                    )
                    signals = []
                    current_positions = []
                    position_symbols = set()
                    position_qty_by_symbol = {}
                
                # Get account value for tier tracking and sizing
                account_value = None
                try:
                    account_check = self.execution_agent.get_account()
                    account_value = float(account_check.equity) if hasattr(account_check, 'equity') else float(account_check.cash)
                    
                    # Initialize tiered sizer if needed (and not already initialized)
                    if self.config.enable_tiered_allocation and not self.tiered_sizer:
                        self.tiered_sizer = initialize_tiered_sizer(self.config, account_value)
                except Exception as e:
                    logger.warning(f"Failed to get account value: {e}")
                
                # Calculate tier exposures if tier tracking enabled
                tier_exposures = None
                if self.tier_tracker and account_value:
                    try:
                        self.tier_tracker.clear_reservations()
                        tier_exposures = self.tier_tracker.calculate_tier_exposure(current_positions, account_value)
                        self.tier_tracker.log_tier_status(tier_exposures)
                    except Exception as e:
                        logger.warning(f"Failed to calculate tier exposures: {e}")
                
                # Load scanner data if using scanner
                scanner_data = None
                if self.config.use_scanner and self.signal_validator:
                    scanner_file = Path(self.config.scanner_file)
                    if scanner_file.exists():
                        try:
                            with open(scanner_file) as f:
                                scanner_data = json.load(f)
                        except Exception as e:
                            logger.warning(f"Failed to load scanner data: {e}")
                
                executed_count = 0
                for signal in signals:
                    if signal.action == SignalAction.HOLD:
                        continue  # Skip HOLD signals
                    
                    execution_result = ExecutionResult(
                        signal=signal,
                        execution_time=datetime.now()
                    )
                    
                    # CRITICAL FIX 1: Check for existing positions before BUY
                    if signal.action == SignalAction.BUY:
                        # Check if we already have a position
                        if signal.symbol in position_symbols:
                            logger.warning(
                                f"🚫 SKIPPING BUY order for {signal.symbol}: "
                                f"Already have an open position. "
                                f"This prevents duplicate orders and over-leveraging."
                            )
                            execution_result.executed = False
                            execution_result.error = "Position already exists"
                            execution_results.append(execution_result)
                            continue
                        
                        # CRITICAL FIX 4: Check order cooldown (prevent multiple orders per day)
                        can_place, reason = self.order_tracker.can_place_order(signal.symbol)
                        if not can_place:
                            logger.warning(
                                f"🚫 SKIPPING BUY order for {signal.symbol}: {reason}"
                            )
                            execution_result.executed = False
                            execution_result.error = reason
                            execution_results.append(execution_result)
                            continue
                        
                        # NEW: Tier exposure check (CRITICAL - prevents drift)
                        if self.tier_tracker and tier_exposures and account_value:
                            tier = self.tier_tracker.get_tier_for_symbol(signal.symbol)
                            if tier:
                                # Estimate proposed position value
                                proposed_value = (signal.qty or 0) * (signal.price or 0)
                                # ATOMIC: Reserve exposure (Problem 2 Fix)
                                approved_tier, tier_reason = self.tier_tracker.reserve_exposure(
                                    tier=tier,
                                    proposed_value=proposed_value,
                                    current_tier_exposure=tier_exposures[tier],
                                    account_value=account_value,
                                    symbol=signal.symbol
                                )
                                
                                if not approved_tier:
                                    logger.warning(
                                        f"🚫 SKIPPING BUY order for {signal.symbol}: Tier exposure check failed - {tier_reason}",
                                        extra={
                                            "symbol": signal.symbol,
                                            "reason": "tier_exposure",
                                            "tier": tier,
                                            "tier_reason": tier_reason
                                        }
                                    )
                                    execution_result.executed = False
                                    execution_result.error = f"Tier exposure: {tier_reason}"
                                    execution_results.append(execution_result)
                                    continue
                        
                        # NEW: Signal freshness check (if using scanner)
                        if self.signal_validator and scanner_data:
                            try:
                                current_price = signal.price
                                if current_price:
                                    validation = self.signal_validator.validate_from_scanner_data(
                                        signal.symbol,
                                        current_price,
                                        scanner_data
                                    )
                                    
                                    if not validation.valid:
                                        logger.warning(
                                            f"🚫 SKIPPING BUY order for {signal.symbol}: Signal freshness check failed - {validation.reason}"
                                        )
                                        execution_result.executed = False
                                        execution_result.error = f"Signal freshness: {validation.reason}"
                                        execution_results.append(execution_result)
                                        continue
                            except Exception as e:
                                logger.warning(f"Signal freshness check failed for {signal.symbol}: {e}")
                        
                        # NEW: Tiered position sizing (if enabled)
                        if self.tiered_sizer and account_value:
                            tier = self.symbol_tier_mapping.get(signal.symbol)
                            if tier:
                                try:
                                    current_price = signal.price
                                    if current_price:
                                        # ALWAYS pass live account_value (Problem 3 Fix)
                                        # Apply market regime scalar to position sizing
                                        regime_scalar = current_regime.risk_scalar if current_regime else 1.0
                                        shares, meta = self.tiered_sizer.calculate_shares(
                                            signal.symbol,
                                            current_price,
                                            tier,
                                            account_value=account_value,  # Live equity, not cached
                                            regime_scalar=regime_scalar  # Market regime risk scalar
                                        )
                                        
                                        if shares and shares > 0:
                                            signal.qty = shares if self.tiered_sizer.use_fractional else int(shares)
                                            signal.price = current_price
                                            logger.info(
                                                f"📊 Tiered sizing for {signal.symbol}: {signal.qty:.4f} shares "
                                                f"(${meta.get('position_notional', 0):,.2f} notional)"
                                            )
                                        else:
                                            logger.warning(
                                                f"🚫 SKIPPING BUY order for {signal.symbol}: Position sizing failed - {meta.get('reason', 'Unknown')}",
                                                extra={
                                                    "symbol": signal.symbol,
                                                    "reason": "position_sizing",
                                                    "tier": tier,
                                                    "sizing_reason": meta.get('reason')
                                                }
                                            )
                                            # Release reserved exposure on failure (Problem 2 Fix)
                                            if self.tier_tracker:
                                                self.tier_tracker.release_exposure(tier, proposed_value, signal.symbol)
                                            execution_result.executed = False
                                            execution_result.error = f"Position sizing: {meta.get('reason', 'Failed')}"
                                            execution_results.append(execution_result)
                                            continue
                                except Exception as e:
                                    logger.warning(f"Tiered sizing failed for {signal.symbol}: {e}")
                    
                    # CRITICAL FIX 2: Check we have position before SELL
                    elif signal.action == SignalAction.SELL:
                        if signal.symbol not in position_symbols:
                            logger.warning(
                                f"🚫 SKIPPING SELL order for {signal.symbol}: "
                                f"No open position found. Cannot sell what we don't own."
                            )
                            execution_result.executed = False
                            execution_result.error = "No position to sell"
                            execution_results.append(execution_result)
                            continue

                        # Clamp SELL qty to broker-reported position quantity
                        available_qty = float(position_qty_by_symbol.get(signal.symbol, 0.0) or 0.0)
                        if available_qty <= 0:
                            logger.warning(
                                f"🚫 SKIPPING SELL order for {signal.symbol}: Broker reports 0 available qty."
                            )
                            execution_result.executed = False
                            execution_result.error = "No available qty to sell"
                            execution_results.append(execution_result)
                            continue

                        desired_qty = float(signal.qty) if signal.qty else available_qty
                        sell_qty = min(desired_qty, available_qty)
                        sell_qty = round(sell_qty, 6)
                        if sell_qty <= 0:
                            logger.warning(
                                f"🚫 SKIPPING SELL order for {signal.symbol}: "
                                f"Computed sell qty <= 0 (desired={desired_qty}, available={available_qty})."
                            )
                            execution_result.executed = False
                            execution_result.error = "Invalid sell qty"
                            execution_results.append(execution_result)
                            continue

                        if signal.qty and float(signal.qty) > available_qty:
                            logger.warning(
                                f"⚠️  Clamping SELL qty for {signal.symbol}: "
                                f"requested={signal.qty} available={available_qty} using={sell_qty}"
                            )
                        signal.qty = sell_qty

                        # A resting protective stop holds these shares at the broker.
                        # Cancel it first, then sell only what the broker reports as free.
                        skip_reason = None
                        try:
                            sellable = self.execution_agent.release_for_exit(signal.symbol)
                            if sellable is None:
                                skip_reason = "Resting stop could not be released; exit not sent"
                            else:
                                sellable = float(sellable)
                                if sellable <= 0:
                                    skip_reason = "Exit already working or position closed"
                                else:
                                    signal.qty = round(min(sell_qty, sellable), 6)
                        except Exception as e:
                            skip_reason = f"Could not release resting stop: {e}"
                        if skip_reason:
                            logger.warning(f"🚫 SKIPPING SELL order for {signal.symbol}: {skip_reason}")
                            execution_result.executed = False
                            execution_result.error = skip_reason
                            execution_results.append(execution_result)
                            continue
                    
                    # CRITICAL FIX 3: Validate position sizing
                    if signal.action == SignalAction.BUY and signal.qty:
                        try:
                            account = self.execution_agent.get_account()
                            account_value = float(account.equity) if hasattr(account, 'equity') else float(account.cash)
                            position_value = signal.qty * (signal.price or 0)
                            
                            if position_value > account_value * 0.25:  # Max 25% per position
                                logger.error(
                                    f"🚫 SKIPPING BUY order for {signal.symbol}: "
                                    f"Position size ${position_value:,.2f} exceeds 25% of account "
                                    f"(${account_value:,.2f}). This is a safety check."
                                )
                                execution_result.executed = False
                                execution_result.error = f"Position size too large: ${position_value:,.2f} > ${account_value * 0.25:,.2f}"
                                execution_results.append(execution_result)
                                continue
                        except Exception as e:
                            logger.error(
                                f"Refusing BUY for {signal.symbol}: position size could not be checked: {e}"
                            )
                            execution_result.executed = False
                            execution_result.error = f"Position size check failed: {e}"
                            execution_results.append(execution_result)
                            continue
                    
                    try:
                        order_request = {
                            "symbol": signal.symbol,
                            "quantity": signal.qty or 1,
                            "side": signal.action.value.lower(),
                            "order_type": "market"
                        }
                        
                        logger.info(
                            f"Placing {signal.action.value} order: {signal.qty or 1} shares of {signal.symbol}"
                        )
                        
                        # Fractional fallback owns any whole-share retry. Do not submit again here.
                        order_id = None
                        if self.config.enable_fractional_shares and signal.qty and signal.qty != int(signal.qty):
                            from models.enums import OrderSide
                            order_side = OrderSide.BUY if signal.action == SignalAction.BUY else OrderSide.SELL
                            order = self.execution_agent.place_order_with_fallback(
                                signal.symbol,
                                signal.qty,
                                order_side,
                                'market'
                            )
                            if not order:
                                execution_result.executed = False
                                execution_result.error = "Order was not accepted"
                                execution_results.append(execution_result)
                                continue
                            order_id = order.id if hasattr(order, 'id') else str(order)
                            execution_result.order_id = order_id
                            execution_result.fill_price = getattr(order, 'filled_avg_price', None) or None
                            execution_result.executed = True
                            executed_count += 1
                        else:
                            result = self.execution_agent.process(order_request)
                            order_id = result.get('order_id')
                            execution_result.order_id = order_id
                            execution_result.executed = True
                            execution_result.fill_price = result.get('fill_price')
                            executed_count += 1
                        
                        logger.info(
                            f"✅ Order submitted for {signal.symbol}: {order_id or 'N/A'}"
                        )
                        
                        # Update position tracking after successful order
                        if signal.action == SignalAction.BUY:
                            position_symbols.add(signal.symbol)
                            # Record order to prevent duplicates within cooldown period
                            self.order_tracker.record_order(signal.symbol)
                        elif signal.action == SignalAction.SELL:
                            position_symbols.discard(signal.symbol)
                            # Clear tracking after SELL so we can buy again later
                            self.order_tracker.clear_tracking(signal.symbol)
                            
                    except Exception as e:
                        execution_result.executed = False
                        execution_result.error = str(e)
                        logger.error(
                            f"ExecutionAgent failed for {signal.symbol}: {e}",
                            exc_info=True,
                            extra={
                                "symbol": signal.symbol,
                                "reason": "execution_error",
                                "error": str(e),
                                "action": signal.action.value
                            }
                        )
                        # Release reserved exposure on execution failure (Problem 2 Fix)
                        if signal.action == SignalAction.BUY and self.tier_tracker:
                            tier_for_release = self.tier_tracker.get_tier_for_symbol(signal.symbol)
                            if tier_for_release:
                                proposed_value = (signal.qty or 0) * (signal.price or 0)
                                if proposed_value > 0:
                                    self.tier_tracker.release_exposure(tier_for_release, proposed_value, signal.symbol)
                                    logger.info(f"🔓 Released reserved exposure for {signal.symbol} after execution failure")
                        # Continue with next trade
                    
                    execution_results.append(execution_result)
                
                if executed_count == 0:
                    logger.info("No trades executed (all signals were HOLD or execution failed)")
            else:
                logger.info("No approved signals to execute")
            
            # Step 6: Audit Agent generates report
            iteration_duration = (datetime.now() - iteration_start).total_seconds()
            
            # Create iteration summary
            iteration_summary = IterationSummary(
                iteration_number=self.iteration,
                timestamp=iteration_start,
                symbols_processed=list(market_data.keys()) if market_data else [],
                signals_generated=len(signals),
                signals_validated=len(signals),
                signals_approved=len([s for s in signals if getattr(s, 'approved', False)]),
                signals_executed=executed_count,
                execution_results=execution_results,
                errors=[],  # Could collect errors from each step
                duration_seconds=iteration_duration
            )
            
            try:
                audit_report = self.audit_agent.process(iteration_summary, execution_results)
                logger.info("Step 6: Audit report generated")
                logger.info(f"Audit Summary: {audit_report.summary[:200]}...")  # First 200 chars
            except Exception as e:
                logger.error(f"AuditAgent failed: {e}", exc_info=True)
                # Continue - audit failure shouldn't stop the system
            
            # Store signals for potential analysis (with cleanup)
            if signals:
                self.all_signals.extend(signals)
                self._cleanup_old_signals()
                
                # Update monitoring metrics
                self.monitoring_metrics["recent_signals"].extend([
                    {
                        "symbol": s.symbol,
                        "action": s.action.value,
                        "confidence": s.confidence,
                        "strategy": s.strategy_name,
                        "timestamp": datetime.now()
                    }
                    for s in signals
                ])
                # Keep only last 100 signals
                if len(self.monitoring_metrics["recent_signals"]) > 100:
                    self.monitoring_metrics["recent_signals"] = \
                        self.monitoring_metrics["recent_signals"][-100:]
            
            # Mark iteration as successful
            self.monitoring_metrics["successful_iterations"] += 1
            
            logger.info(f"Iteration {self.iteration} completed in {iteration_duration:.2f} seconds")
            
        except TradingSystemError as e:
            logger.error(
                f"Trading system error in iteration {self.iteration}: {e.message}",
                extra={"correlation_id": e.correlation_id}
            )
            self.monitoring_metrics["failed_iterations"] += 1
        except Exception as e:
            logger.exception(f"Unexpected error in iteration {self.iteration}")
            self.monitoring_metrics["failed_iterations"] += 1
    
    def get_monitoring_metrics(self) -> Dict[str, Any]:
        """
        Get monitoring metrics for dashboard.
        
        Returns:
            Dictionary with all monitoring metrics
        """
        llm_total = (
            self.monitoring_metrics["llm_success_count"] + 
            self.monitoring_metrics["llm_failure_count"]
        )
        llm_success_rate = (
            (self.monitoring_metrics["llm_success_count"] / llm_total * 100)
            if llm_total > 0 else 0.0
        )
        
        return {
            "iteration_count": self.iteration,
            "total_iterations": self.monitoring_metrics["total_iterations"],
            "successful_iterations": self.monitoring_metrics["successful_iterations"],
            "failed_iterations": self.monitoring_metrics["failed_iterations"],
            "llm_success_count": self.monitoring_metrics["llm_success_count"],
            "llm_failure_count": self.monitoring_metrics["llm_failure_count"],
            "llm_success_rate": round(llm_success_rate, 2),
            "recent_signals": self.monitoring_metrics["recent_signals"],
            "recent_equity_values": self.monitoring_metrics["recent_equity_values"],
            "circuit_breaker": self.circuit_breaker.get_metrics()
        }
            # Continue running - don't crash on single iteration failure

