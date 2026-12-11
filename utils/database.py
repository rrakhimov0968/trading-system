"""Database utilities for persistence and state management."""
import os
import logging
from typing import Optional, List, Dict, Any
from datetime import datetime
from contextlib import contextmanager
import uuid

from sqlalchemy import (
    Column, String, Float, Integer, DateTime, Boolean, Text, Enum,
    create_engine, ForeignKey
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session, relationship
from sqlalchemy.exc import SQLAlchemyError, IntegrityError

from models.signal import SignalAction, TradingSignal
from models.audit import ExecutionResult, IterationSummary, AuditReport
from config.settings import DatabaseConfig, AppConfig
import json

logger = logging.getLogger(__name__)

Base = declarative_base()


def _redact_db_url(db_url: str) -> str:
    """Hide a password embedded in a database URL before it is logged."""
    import re
    return re.sub(r"://([^:/@]+):([^@]+)@", r"://\1:***@", db_url)


class TradeHistory(Base):
    """Trade history table for persisting executed trades."""
    __tablename__ = 'trade_history'
    
    id = Column(String, primary_key=True)  # Correlation ID
    symbol = Column(String, nullable=False, index=True)
    action = Column(Enum(SignalAction), nullable=False)
    strategy_name = Column(String, nullable=False)
    qty = Column(Float)
    price = Column(Float, nullable=False)
    fill_price = Column(Float)  # Actual execution price
    stop_loss = Column(Float)
    take_profit = Column(Float)
    risk_amount = Column(Float)
    confidence = Column(Float)
    timestamp = Column(DateTime, nullable=False, index=True)
    execution_time = Column(DateTime)
    order_id = Column(String, index=True)
    executed = Column(Boolean, default=False)
    error = Column(Text)
    
    # Quantitative metrics
    sharpe = Column(Float)
    drawdown = Column(Float)
    expectancy = Column(Float)
    
    # Additional metadata
    reasoning = Column(Text)
    correlation_id = Column(String, index=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)


class BrokerOrderState(Base):
    """Broker status and cumulative fill state for an acknowledged order."""
    __tablename__ = "broker_order_state"

    order_id = Column(String, primary_key=True)
    status = Column(String, nullable=False)
    filled_qty = Column(Float)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class EquityCurve(Base):
    """Equity curve tracking table."""
    __tablename__ = 'equity_curve'
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    timestamp = Column(DateTime, nullable=False, index=True)
    equity = Column(Float, nullable=False)
    cash = Column(Float)
    buying_power = Column(Float)
    total_return = Column(Float)
    daily_return = Column(Float)
    
    created_at = Column(DateTime, default=datetime.utcnow)


class RiskMetrics(Base):
    """Risk metrics tracking table."""
    __tablename__ = 'risk_metrics'
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    timestamp = Column(DateTime, nullable=False, index=True)
    
    # Position metrics
    total_positions = Column(Integer, default=0)
    total_exposure = Column(Float, default=0.0)
    max_position_size = Column(Float)
    
    # Risk metrics
    portfolio_value = Column(Float)
    daily_pnl = Column(Float, default=0.0)
    total_pnl = Column(Float, default=0.0)
    max_drawdown = Column(Float)
    sharpe_ratio = Column(Float)
    
    # Risk limits
    risk_per_trade = Column(Float)
    daily_loss_limit = Column(Float)
    current_daily_loss = Column(Float, default=0.0)
    
    created_at = Column(DateTime, default=datetime.utcnow)


class BacktestResults(Base):
    """Backtest results table for strategy validation."""
    __tablename__ = 'backtest_results'
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    strategy_name = Column(String, nullable=False, index=True)
    symbol = Column(String, nullable=False, index=True)
    start_date = Column(DateTime, nullable=False)
    end_date = Column(DateTime, nullable=False)
    
    # Performance metrics
    total_return = Column(Float)
    sharpe_ratio = Column(Float)
    max_drawdown = Column(Float)
    win_rate = Column(Float)
    total_trades = Column(Integer)
    avg_trade_return = Column(Float)
    
    # Validation status
    passed = Column(Boolean, default=False, index=True)
    min_sharpe = Column(Float)
    max_drawdown_threshold = Column(Float)
    min_win_rate = Column(Float)
    
    # Additional metadata
    parameters = Column(Text)  # JSON string of strategy parameters
    risk_free_rate = Column(Float)  # Risk-free rate used for Sharpe
    initial_cash = Column(Float)
    commission = Column(Float)
    
    # Walk-forward info
    is_walk_forward = Column(Boolean, default=False)
    walk_forward_period = Column(Integer)  # Which period in walk-forward
    
    created_at = Column(DateTime, default=datetime.utcnow, index=True)


class IterationLog(Base):
    """Iteration summary log table."""
    __tablename__ = 'iteration_log'
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    iteration_number = Column(Integer, nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    
    # Counts
    symbols_processed = Column(Text)  # JSON array
    signals_generated = Column(Integer, default=0)
    signals_validated = Column(Integer, default=0)
    signals_approved = Column(Integer, default=0)
    signals_executed = Column(Integer, default=0)
    
    # Performance
    duration_seconds = Column(Float, default=0.0)
    errors = Column(Text)  # JSON array
    
    created_at = Column(DateTime, default=datetime.utcnow)


class AuditReportLog(Base):
    """Audit report log table."""
    __tablename__ = 'audit_report_log'
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    report_type = Column(String, nullable=False, index=True)  # "iteration", "daily", "weekly"
    timestamp = Column(DateTime, nullable=False, index=True)
    summary = Column(Text, nullable=False)
    recommendations = Column(Text)
    metrics = Column(Text)  # JSON
    
    created_at = Column(DateTime, default=datetime.utcnow)


class DatabaseManager:
    """
    Database manager for persisting trading system state.
    
    Handles all database operations including trade history, equity curve,
    risk metrics, and iteration logs.
    """
    
    def __init__(self, config: Optional[AppConfig] = None):
        """
        Initialize database manager.
        
        Args:
            config: Application configuration. If None, loads from environment.
        """
        if config is None:
            from config.settings import get_config
            config = get_config()
        
        self.config = config
        self.db_config = config.database
        
        if not self.db_config:
            self.db_config = DatabaseConfig.from_env()
            db_url = self.db_config.url
        else:
            db_url = self.db_config.url
            
        # Create engine
        # SQLite doesn't support pool_size and max_overflow
        engine_kwargs = {
            "echo": self.db_config.echo if self.db_config else False,
            "pool_pre_ping": True  # Verify connections before using
        }
        
        # Only add pool parameters for non-SQLite databases
        if not db_url.startswith("sqlite"):
            engine_kwargs["pool_size"] = self.db_config.pool_size if self.db_config else 5
            engine_kwargs["max_overflow"] = self.db_config.max_overflow if self.db_config else 10
        
        try:
            self.engine = create_engine(db_url, **engine_kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Could not initialize database at {_redact_db_url(db_url)} ({type(exc).__name__})"
            ) from None

        # Create session factory
        self.Session = sessionmaker(bind=self.engine)
        
        # Create tables
        Base.metadata.create_all(self.engine)
        
        logger.info(f"DatabaseManager initialized with URL: {_redact_db_url(db_url)}")
    
    @contextmanager
    def session(self):
        """
        Context manager for database sessions.
        
        Usage:
            with db.session() as session:
                # Use session
        """
        session = self.Session()
        try:
            yield session
            session.commit()
        except SQLAlchemyError as e:
            session.rollback()
            logger.exception(f"Database error: {e}")
            raise
        finally:
            session.close()
    
    def generate_correlation_id(self) -> str:
        """Generate a correlation ID for tracking."""
        return str(uuid.uuid4())
    
    def log_trade(
        self,
        signal: TradingSignal,
        execution_result: Optional[ExecutionResult] = None,
        correlation_id: Optional[str] = None
    ) -> str:
        """
        Log a trade to the database.
        
        Args:
            signal: TradingSignal object
            execution_result: Optional ExecutionResult from execution
            correlation_id: Optional correlation ID (generated if not provided)
        
        Returns:
            Correlation ID for the logged trade
        """
        if correlation_id is None:
            correlation_id = self.generate_correlation_id()
        
        try:
            with self.session() as session:
                # Extract execution details if available
                fill_price = None
                quantity = signal.qty
                order_id = None
                executed = False
                execution_time = None
                error = None
                
                if execution_result:
                    fill_price = execution_result.fill_price
                    if execution_result.order_status is not None:
                        quantity = execution_result.filled_qty if execution_result.executed else None
                    order_id = execution_result.order_id
                    executed = execution_result.executed
                    execution_time = execution_result.execution_time or datetime.utcnow()
                    error = execution_result.error
                
                if order_id and execution_result.order_status:
                    session.merge(BrokerOrderState(
                        order_id=str(order_id),
                        status=execution_result.order_status,
                        filled_qty=execution_result.filled_qty,
                    ))

                # Extract quantitative metrics (if available in signal)
                sharpe = getattr(signal, 'sharpe', None)
                drawdown = getattr(signal, 'drawdown', None)
                expectancy = getattr(signal, 'expectancy', None)
                
                # One row per broker order. The iteration correlation id is metadata,
                # not the primary key, so several fills in one loop do not overwrite
                # each other.
                existing_trade = None
                if order_id:
                    existing_trade = session.query(TradeHistory).filter_by(order_id=order_id).first()
                trade_id = existing_trade.id if existing_trade else str(uuid.uuid4())
                
                if existing_trade:
                    # Update existing trade
                    existing_trade.symbol = signal.symbol
                    existing_trade.action = signal.action
                    existing_trade.strategy_name = signal.strategy_name
                    existing_trade.qty = quantity
                    existing_trade.price = signal.price
                    existing_trade.fill_price = fill_price
                    existing_trade.stop_loss = signal.stop_loss
                    existing_trade.take_profit = signal.take_profit
                    existing_trade.risk_amount = signal.risk_amount
                    existing_trade.confidence = signal.confidence
                    existing_trade.timestamp = signal.timestamp
                    existing_trade.execution_time = execution_time
                    existing_trade.order_id = order_id
                    existing_trade.executed = executed
                    existing_trade.error = error
                    existing_trade.sharpe = sharpe
                    existing_trade.drawdown = drawdown
                    existing_trade.expectancy = expectancy
                    existing_trade.reasoning = signal.reasoning
                    existing_trade.correlation_id = correlation_id
                    logger.debug(f"Updated existing trade for {signal.symbol} with correlation_id {correlation_id}")
                else:
                    # Insert new trade
                    trade = TradeHistory(
                        id=trade_id,
                        symbol=signal.symbol,
                        action=signal.action,
                        strategy_name=signal.strategy_name,
                        qty=quantity,
                        price=signal.price,
                        fill_price=fill_price,
                        stop_loss=signal.stop_loss,
                        take_profit=signal.take_profit,
                        risk_amount=signal.risk_amount,
                        confidence=signal.confidence,
                        timestamp=signal.timestamp,
                        execution_time=execution_time,
                        order_id=order_id,
                        executed=executed,
                        error=error,
                        sharpe=sharpe,
                        drawdown=drawdown,
                        expectancy=expectancy,
                        reasoning=signal.reasoning,
                        correlation_id=correlation_id
                    )
                    session.add(trade)
                    logger.debug(f"Logged trade for {signal.symbol} with correlation_id {correlation_id}")
            
            return correlation_id
            
        except IntegrityError as e:
            # Handle race condition where another process inserted the same trade
            logger.warning(f"Trade with correlation_id {correlation_id} already exists, skipping duplicate insert")
            return correlation_id
        except Exception as e:
            logger.exception(f"Failed to log trade: {e}")
            raise
    
    def executed_order_ids(self, order_ids: List[str]) -> set:
        """Order ids that already have a positive fill in trade history."""
        wanted = [order_id for order_id in order_ids if order_id]
        if not wanted:
            return set()
        with self.session() as session:
            rows = session.query(TradeHistory.order_id).filter(
                TradeHistory.order_id.in_(wanted),
                TradeHistory.executed == True,  # noqa: E712
                TradeHistory.fill_price.isnot(None),
            ).all()
            return {row[0] for row in rows}

    def reconcile_order_fills(self, execution_agent) -> None:
        terminal = {"filled", "canceled", "expired", "rejected", "replaced"}
        with self.session() as session:
            pending = [
                row.order_id for row in session.query(BrokerOrderState)
                .filter(~BrokerOrderState.status.in_(terminal))
                .order_by(BrokerOrderState.updated_at)
                .limit(50)
            ]
        for order_id in pending:
            try:
                result = execution_agent.order_result(execution_agent.client.get_order_by_id(order_id))
                with self.session() as session:
                    state = session.get(BrokerOrderState, order_id)
                    trade = session.query(TradeHistory).filter_by(order_id=order_id).first()
                    if not state or not trade or state.status in terminal:
                        continue
                    filled_qty = result.get("filled_qty") or 0
                    price = result.get("fill_price")
                    if filled_qty < (state.filled_qty or 0) or (filled_qty > 0 and not price):
                        continue
                    state.status = result["status"] or state.status
                    state.filled_qty = filled_qty
                    state.updated_at = datetime.utcnow()
                    if filled_qty > 0:
                        trade.executed = True
                        trade.qty = filled_qty
                        trade.fill_price = price
                        trade.execution_time = datetime.utcnow()
            except Exception:
                logger.exception("Could not reconcile broker order %s", order_id)

    def log_iteration(self, iteration_summary: IterationSummary) -> str:
        """
        Log an iteration summary to the database.
        
        Args:
            iteration_summary: IterationSummary object
        
        Returns:
            ID of the logged iteration
        """
        import json
        
        iteration_id = self.generate_correlation_id()
        
        try:
            with self.session() as session:
                iteration_log = IterationLog(
                    id=iteration_id,
                    iteration_number=iteration_summary.iteration_number,
                    timestamp=iteration_summary.timestamp,
                    symbols_processed=json.dumps(iteration_summary.symbols_processed),
                    signals_generated=iteration_summary.signals_generated,
                    signals_validated=iteration_summary.signals_validated,
                    signals_approved=iteration_summary.signals_approved,
                    signals_executed=iteration_summary.signals_executed,
                    duration_seconds=iteration_summary.duration_seconds,
                    errors=json.dumps(iteration_summary.errors) if iteration_summary.errors else None
                )
                
                session.add(iteration_log)
                logger.debug(f"Logged iteration {iteration_summary.iteration_number}")
            
            return iteration_id
            
        except Exception as e:
            logger.exception(f"Failed to log iteration: {e}")
            raise
    
    def log_audit_report(self, audit_report: AuditReport) -> str:
        """
        Log an audit report to the database.
        
        Args:
            audit_report: AuditReport object
        
        Returns:
            ID of the logged report
        """
        import json
        
        report_id = self.generate_correlation_id()
        
        try:
            with self.session() as session:
                report_log = AuditReportLog(
                    id=report_id,
                    report_type=audit_report.report_type,
                    timestamp=audit_report.timestamp,
                    summary=audit_report.summary,
                    recommendations=audit_report.recommendations,
                    metrics=json.dumps(audit_report.metrics) if audit_report.metrics else None
                )
                
                session.add(report_log)
                logger.debug(f"Logged audit report: {audit_report.report_type}")
            
            return report_id
            
        except Exception as e:
            logger.exception(f"Failed to log audit report: {e}")
            raise
    
    def log_equity_snapshot(
        self,
        equity: float,
        cash: Optional[float] = None,
        buying_power: Optional[float] = None,
        timestamp: Optional[datetime] = None
    ) -> str:
        """
        Log an equity curve snapshot.
        
        Args:
            equity: Current equity value
            cash: Current cash balance
            buying_power: Current buying power
            timestamp: Optional timestamp (uses now if not provided)
        
        Returns:
            ID of the logged snapshot
        """
        snapshot_id = self.generate_correlation_id()
        
        try:
            with self.session() as session:
                snap_ts = timestamp or datetime.utcnow()
                first_snapshot = session.query(EquityCurve).order_by(
                    EquityCurve.timestamp.asc()
                ).first()
                day_start = datetime(snap_ts.year, snap_ts.month, snap_ts.day)
                prev_day_snapshot = session.query(EquityCurve).filter(
                    EquityCurve.timestamp < day_start
                ).order_by(EquityCurve.timestamp.desc()).first()

                total_return = None
                daily_return = None

                if first_snapshot and first_snapshot.equity and first_snapshot.equity > 0:
                    total_return = ((equity - first_snapshot.equity) / first_snapshot.equity) * 100

                daily_base = prev_day_snapshot or first_snapshot
                if daily_base and daily_base.equity and daily_base.equity > 0:
                    daily_return = ((equity - daily_base.equity) / daily_base.equity) * 100

                snapshot = EquityCurve(
                    id=snapshot_id,
                    timestamp=snap_ts,
                    equity=equity,
                    cash=cash,
                    buying_power=buying_power,
                    total_return=total_return,
                    daily_return=daily_return
                )
                
                session.add(snapshot)
                logger.debug(f"Logged equity snapshot: ${equity:.2f}")
            
            return snapshot_id
            
        except Exception as e:
            logger.exception(f"Failed to log equity snapshot: {e}")
            raise
    
    def log_risk_metrics(
        self,
        portfolio_value: Optional[float] = None,
        daily_pnl: float = 0.0,
        total_pnl: float = 0.0,
        max_drawdown: Optional[float] = None,
        sharpe_ratio: Optional[float] = None,
        **kwargs
    ) -> str:
        """
        Log risk metrics snapshot.
        
        Args:
            portfolio_value: Current portfolio value
            daily_pnl: Daily profit/loss
            total_pnl: Total profit/loss
            max_drawdown: Maximum drawdown percentage
            sharpe_ratio: Sharpe ratio
            **kwargs: Additional risk metrics
        
        Returns:
            ID of the logged metrics
        """
        metrics_id = self.generate_correlation_id()
        
        try:
            with self.session() as session:
                metrics = RiskMetrics(
                    id=metrics_id,
                    timestamp=datetime.utcnow(),
                    total_positions=kwargs.get('total_positions', 0),
                    total_exposure=kwargs.get('total_exposure', 0.0),
                    max_position_size=kwargs.get('max_position_size'),
                    portfolio_value=portfolio_value,
                    daily_pnl=daily_pnl,
                    total_pnl=total_pnl,
                    max_drawdown=max_drawdown,
                    sharpe_ratio=sharpe_ratio,
                    risk_per_trade=kwargs.get('risk_per_trade'),
                    daily_loss_limit=kwargs.get('daily_loss_limit'),
                    current_daily_loss=kwargs.get('current_daily_loss', 0.0)
                )
                
                session.add(metrics)
                logger.debug(f"Logged risk metrics")
            
            return metrics_id
            
        except Exception as e:
            logger.exception(f"Failed to log risk metrics: {e}")
            raise
    
    def get_trade_history(
        self,
        symbol: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        limit: int = 100
    ) -> List[TradeHistory]:
        """
        Query trade history.
        
        Args:
            symbol: Optional symbol filter
            start_date: Optional start date filter
            end_date: Optional end date filter
            limit: Maximum number of results
        
        Returns:
            List of TradeHistory records (expired from session, access attributes immediately)
        """
        try:
            with self.session() as session:
                query = session.query(TradeHistory)
                
                if symbol:
                    query = query.filter(TradeHistory.symbol == symbol)
                
                if start_date:
                    query = query.filter(TradeHistory.timestamp >= start_date)
                
                if end_date:
                    query = query.filter(TradeHistory.timestamp <= end_date)
                
                query = query.order_by(TradeHistory.timestamp.desc()).limit(limit)
                
                # Expire objects to avoid DetachedInstanceError - access attributes in tests
                results = query.all()
                session.expunge_all()  # Detach objects from session
                return results
                
        except Exception as e:
            logger.exception(f"Failed to query trade history: {e}")
            return []
    
    def get_open_positions_with_strategy(self) -> List[Dict[str, Any]]:
        """
        Get all open positions with their strategy information.
        
        An open position is a BUY order that hasn't been closed by a SELL order.
        This queries TradeHistory for the most recent executed BUY order per symbol
        that hasn't been offset by a SELL order.
        
        Returns:
            List of dictionaries with position info:
            {
                'symbol': str,
                'strategy_name': str,
                'entry_price': float,
                'qty': int,
                'stop_loss': float,
                'timestamp': datetime,
                'opened_at': datetime,
                'correlation_id': str
            }
        """
        try:
            with self.session() as session:
                # Walk executed orders chronologically so closed historical lots
                # reset cleanly and never pollute the cost basis of a new trade.
                orders = session.query(TradeHistory).filter(
                    TradeHistory.executed == True,
                    TradeHistory.action.in_([SignalAction.BUY, SignalAction.SELL])
                ).order_by(TradeHistory.timestamp.asc(), TradeHistory.created_at.asc()).all()

                position_map: Dict[str, Dict[str, Any]] = {}

                for order in orders:
                    qty = float(order.qty or 0.0)
                    if qty <= 0:
                        continue
                    price = float(order.fill_price or order.price or 0.0)

                    if order.action == SignalAction.BUY:
                        opened_at = order.execution_time or order.timestamp
                        if order.symbol not in position_map:
                            position_map[order.symbol] = {
                                'symbol': order.symbol,
                                'strategy_name': order.strategy_name,
                                'entry_price': price,
                                'qty': qty,
                                'stop_loss': order.stop_loss,
                                'timestamp': order.timestamp,
                                'opened_at': opened_at,
                                'correlation_id': order.correlation_id or order.id,
                            }
                        else:
                            existing = position_map[order.symbol]
                            total_qty = existing['qty'] + qty
                            existing_value = existing['entry_price'] * existing['qty']
                            new_value = price * qty
                            existing['entry_price'] = (
                                (existing_value + new_value) / total_qty if total_qty > 0 else existing['entry_price']
                            )
                            existing['qty'] = total_qty
                            existing['strategy_name'] = order.strategy_name or existing['strategy_name']
                            # The position opened on the first fill. A later add must
                            # not move that time, or pre-entry bars become eligible.
                    elif order.action == SignalAction.SELL:
                        if order.symbol in position_map:
                            position_map[order.symbol]['qty'] -= qty
                            if position_map[order.symbol]['qty'] <= 1e-9:
                                del position_map[order.symbol]

                open_positions = [
                    pos for pos in position_map.values()
                    if pos['qty'] > 1e-9
                ]
                
                logger.debug(f"Found {len(open_positions)} open positions with strategy info")
                return open_positions
                
        except Exception as e:
            logger.exception(f"Failed to query open positions: {e}")
            return []
    
    def get_equity_curve(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        limit: int = 1000
    ) -> List[EquityCurve]:
        """
        Query equity curve data.
        
        Args:
            start_date: Optional start date filter
            end_date: Optional end date filter
            limit: Maximum number of results
        
        Returns:
            List of EquityCurve records (expired from session, access attributes immediately)
        """
        try:
            with self.session() as session:
                query = session.query(EquityCurve)
                
                if start_date:
                    query = query.filter(EquityCurve.timestamp >= start_date)
                
                if end_date:
                    query = query.filter(EquityCurve.timestamp <= end_date)
                
                query = query.order_by(EquityCurve.timestamp.asc()).limit(limit)
                
                # Expire objects to avoid DetachedInstanceError - access attributes in tests
                results = query.all()
                session.expunge_all()  # Detach objects from session
                return results
                
        except Exception as e:
            logger.exception(f"Failed to query equity curve: {e}")
            return []
    
    def log_backtest_result(
        self,
        strategy_name: str,
        symbol: str,
        start_date: datetime,
        end_date: datetime,
        total_return: float,
        sharpe_ratio: float,
        max_drawdown: float,
        win_rate: float,
        total_trades: int,
        avg_trade_return: float,
        passed: bool,
        min_sharpe: float,
        max_drawdown_threshold: float,
        min_win_rate: float,
        parameters: Optional[Dict[str, Any]] = None,
        risk_free_rate: float = 0.04,
        initial_cash: float = 10000.0,
        commission: float = 0.001,
        is_walk_forward: bool = False,
        walk_forward_period: Optional[int] = None
    ) -> str:
        """
        Log backtest result to database.
        
        Args:
            strategy_name: Strategy name
            symbol: Stock symbol
            start_date: Backtest start date
            end_date: Backtest end date
            total_return: Total return percentage
            sharpe_ratio: Sharpe ratio
            max_drawdown: Maximum drawdown percentage
            win_rate: Win rate percentage
            total_trades: Total number of trades
            avg_trade_return: Average trade return
            passed: Whether strategy passed validation
            min_sharpe: Minimum Sharpe threshold used
            max_drawdown_threshold: Maximum drawdown threshold used
            min_win_rate: Minimum win rate threshold used
            parameters: Strategy parameters (dict, will be JSON encoded)
            risk_free_rate: Risk-free rate used
            initial_cash: Initial capital
            commission: Commission rate
            is_walk_forward: Whether this is a walk-forward result
            walk_forward_period: Period number if walk-forward
        
        Returns:
            ID of the logged result
        """
        result_id = self.generate_correlation_id()
        
        try:
            with self.session() as session:
                result = BacktestResults(
                    id=result_id,
                    strategy_name=strategy_name,
                    symbol=symbol,
                    start_date=start_date,
                    end_date=end_date,
                    total_return=total_return,
                    sharpe_ratio=sharpe_ratio,
                    max_drawdown=max_drawdown,
                    win_rate=win_rate,
                    total_trades=total_trades,
                    avg_trade_return=avg_trade_return,
                    passed=passed,
                    min_sharpe=min_sharpe,
                    max_drawdown_threshold=max_drawdown_threshold,
                    min_win_rate=min_win_rate,
                    parameters=json.dumps(parameters) if parameters else None,
                    risk_free_rate=risk_free_rate,
                    initial_cash=initial_cash,
                    commission=commission,
                    is_walk_forward=is_walk_forward,
                    walk_forward_period=walk_forward_period
                )
                
                session.add(result)
                logger.debug(f"Logged backtest result for {strategy_name} on {symbol}")
            
            return result_id
            
        except Exception as e:
            logger.exception(f"Failed to log backtest result: {e}")
            raise
    
    def get_backtest_results(
        self,
        strategy_name: Optional[str] = None,
        symbol: Optional[str] = None,
        passed_only: bool = False,
        limit: int = 100
    ) -> List[BacktestResults]:
        """
        Query backtest results.
        
        Args:
            strategy_name: Optional strategy filter
            symbol: Optional symbol filter
            passed_only: Only return passed results
            limit: Maximum number of results
        
        Returns:
            List of BacktestResults records
        """
        try:
            with self.session() as session:
                query = session.query(BacktestResults)
                
                if strategy_name:
                    query = query.filter(BacktestResults.strategy_name == strategy_name)
                
                if symbol:
                    query = query.filter(BacktestResults.symbol == symbol)
                
                if passed_only:
                    query = query.filter(BacktestResults.passed == True)
                
                query = query.order_by(BacktestResults.created_at.desc()).limit(limit)
                
                results = query.all()
                session.expunge_all()
                return results
                
        except Exception as e:
            logger.exception(f"Failed to query backtest results: {e}")
            return []
    
    def health_check(self) -> Dict[str, Any]:
        """
        Check database health.
        
        Returns:
            Dictionary with health status
        """
        try:
            with self.session() as session:
                # Try a simple query using SQLAlchemy
                from sqlalchemy import text
                session.execute(text("SELECT 1"))
                return {"status": "healthy", "database": "accessible"}
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}

