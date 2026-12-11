"""Execution agent for trade execution via Alpaca API."""
import fcntl
import math
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Dict, Any
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    GetOrdersRequest,
    MarketOrderRequest,
    LimitOrderRequest,
    StopOrderRequest,
    StopLossRequest,
)
from alpaca.trading.enums import (
    OrderSide as AlpacaOrderSide,
    OrderClass,
    QueryOrderStatus,
    TimeInForce,
    TimeInForce as AlpacaTimeInForce,
)
from alpaca.common.exceptions import APIError as AlpacaAPIError
from requests import Session
from requests.adapters import HTTPAdapter

from agents.base import BaseAgent
from core.entry_guard import DefiniteOrderRejection, submit_entry, positive
from core.market_hours import is_market_open
from core.signal_validator import SignalValidator
from models.enums import OrderSide
from models.validation import (
    validate_symbol,
    validate_quantity,
    validate_order_side
)
from utils.exceptions import ExecutionError, APIError, ValidationError
from utils.retry import retry_with_backoff, RetryConfig
from utils.rate_limiter import get_rate_limiter


# Order types that rest below the market to protect a long position.
_PROTECTIVE_ORDER_TYPES = {"stop", "stop_limit", "trailing_stop"}


def _optional_float(value: Any) -> Optional[float]:
    """Return a float only when the broker actually sent a number."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, str)):
        try:
            number = float(value)
            return number if math.isfinite(number) else None
        except ValueError:
            return None
    return None


class BrokerHTTPAdapter(HTTPAdapter):
    def send(self, request, **kwargs):
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = (5, 10)
        return super().send(request, **kwargs)


class ExecutionAgent(BaseAgent):
    """
    Agent responsible for executing trades via broker API.
    
    This is a code-only agent with no LLM involvement in the execution path.
    Focus: Reliability, speed, error handling, logging.
    """
    
    def __init__(self, config=None):
        """
        Initialize the execution agent.
        
        Args:
            config: Application configuration. If None, loads from environment.
        """
        super().__init__(config)
        
        # Fractional shares support flags
        self._fractional_supported = None
        self._fractional_test_done = False
        self._market_data_client = None
        
        # Initialize rate limiter for API calls
        # Use same limit as DataAgent: 200 requests/minute (shared limit for account)
        # Note: Alpaca's limit is per account, so we need to be conservative
        self.rate_limiter = get_rate_limiter(
            name="alpaca_trading",  # Shared with other trading operations
            max_requests=200,  # Same as data API - shared account limit
            window_seconds=60
        )
        self.log_info(f"Rate limiter configured: 200 requests/minute")
        
        # Validate routing before handing credentials to the SDK.
        paper = self.config.alpaca.paper
        expected = "https://paper-api.alpaca.markets" if paper else "https://api.alpaca.markets"
        override = self.config.alpaca.base_url
        if (self.config.trading_mode.value == "paper") != paper:
            raise ExecutionError("Broker routing disagrees with trading mode")
        if not paper and os.getenv("ALLOW_LIVE_TRADING") != "true":
            raise ExecutionError("Live broker access requires ALLOW_LIVE_TRADING=true")
        if override and override.rstrip("/") != expected:
            raise ExecutionError("Broker URL override does not match the selected Alpaca environment")

        # Initialize Alpaca client
        try:
            self.client = TradingClient(
                api_key=self.config.alpaca.api_key,
                secret_key=self.config.alpaca.secret_key,
                paper=self.config.alpaca.paper,
                url_override=self.config.alpaca.base_url
            )
            if isinstance(getattr(self.client, "_session", None), Session):
                self.client._session.mount("https://", BrokerHTTPAdapter())
            self.log_info(
                f"ExecutionAgent initialized (mode: {'PAPER' if self.config.alpaca.paper else 'LIVE'})"
            )
        except Exception as e:
            error = self.handle_error(
                e,
                context={"component": "TradingClient", "config": self.config.alpaca.paper}
            )
            raise ExecutionError(
                "Failed to initialize Alpaca client",
                correlation_id=self._correlation_id,
                details={"original_error": str(e)}
            ) from error
    
    def process(self, order_request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process an order request.
        
        This is the main entry point for the agent.
        
        Args:
            order_request: Dictionary with order details:
                - symbol: str
                - quantity: int
                - side: str ("buy" or "sell")
                - order_type: str (default: "market")
                - limit_price: Optional[float] (for limit orders)
        
        Returns:
            Dictionary with execution result
        
        Raises:
            ExecutionError: If execution fails
            ValidationError: If order request is invalid
        """
        self.generate_correlation_id()
        self.log_info("Processing order request", order_request=order_request)
        
        try:
            # Validate inputs
            symbol = validate_symbol(order_request["symbol"])
            qty = validate_quantity(order_request["quantity"])
            side = validate_order_side(order_request["side"])
            
            # Execute order
            if order_request.get("order_type", "market") == "market":
                order = self.place_market_order(
                    symbol,
                    qty,
                    side,
                    client_order_id=order_request.get("client_order_id"),
                )
            else:
                raise ExecutionError(
                    f"Unsupported order type: {order_request['order_type']}",
                    correlation_id=self._correlation_id
                )
            
            return self.order_result(order)
            
        except (ValidationError, DefiniteOrderRejection):
            raise
        except Exception as e:
            error = self.handle_error(e, context={"order_request": order_request})
            raise ExecutionError(
                f"Failed to process order: {str(e)}",
                correlation_id=self._correlation_id,
                details={"original_error": str(e)}
            ) from error
    
    def order_result(self, order: Any) -> Dict[str, Any]:
        return {
            "order_id": str(order.id),
            "symbol": getattr(order, "symbol", None),
            "quantity": getattr(order, "qty", None),
            "side": self._order_field(order, "side"),
            "status": self._order_field(order, "status"),
            "filled_qty": _optional_float(getattr(order, "filled_qty", None)),
            "fill_price": _optional_float(getattr(order, "filled_avg_price", None)),
            "correlation_id": self._correlation_id,
        }

    def submit_guarded_entry(self, symbol, quantity, stop_price, entry_allowed, *, scanner_data=None):
        """Submit a price-bounded BUY with protection for whole shares."""
        symbol = validate_symbol(symbol)
        quantity = validate_quantity(quantity)
        if quantity != int(quantity):
            if not self.config.enable_fractional_shares:
                raise ExecutionError("Fractional entries are disabled")
            asset = self.client.get_asset(symbol)
            if getattr(asset, "fractionable", None) is not True:
                raise ExecutionError(f"Fractional entry not confirmed for {symbol}")
        limit_price = round(positive(self._reference_price(symbol, OrderSide.BUY, max_age_seconds=60)), 2)
        stop_price = round(positive(stop_price), 2)
        if self.config.use_scanner:
            if not scanner_data or not scanner_data.get("scan_timestamp"):
                raise ExecutionError("Scanner timestamp is required for scanner-driven entries")
            validator = SignalValidator(
                max_gap_pct=self.config.max_gap_pct,
                max_signal_age_hours=self.config.max_signal_age_hours,
            )
            validation = validator.validate_from_scanner_data(symbol, limit_price, scanner_data)
            if not validation.valid:
                raise ExecutionError(validation.reason)

        def send(intent_id):
            protection = {}
            if quantity == int(quantity):
                protection = {"order_class": OrderClass.OTO, "stop_loss": StopLossRequest(stop_price=stop_price)}
            request = LimitOrderRequest(
                symbol=symbol, qty=quantity, side=AlpacaOrderSide.BUY,
                limit_price=limit_price, time_in_force=TimeInForce.DAY,
                client_order_id=intent_id, **protection,
            )
            return self.order_result(self._submit_idempotent(request))

        return submit_entry(
            self, symbol, quantity, limit_price, stop_price, send,
            lambda: is_market_open() and entry_allowed()
        )

    @retry_with_backoff(
        config=RetryConfig(max_attempts=3, initial_delay=1.0),
    )
    def get_account(self):
        """
        Get account information with retry logic.
        
        Returns:
            Account object from Alpaca API
        
        Raises:
            APIError: If API call fails after retries
        """
        try:
            # Acquire rate limiter before making API call
            if not self.rate_limiter.acquire(blocking=True, timeout=60.0):
                raise APIError(
                    "Rate limiter timeout - too many requests",
                    status_code=429,
                    correlation_id=self._correlation_id
                )
            
            self.log_debug("Fetching account information")
            account = self.client.get_account()
            self.log_info(
                "Account information retrieved",
                cash=account.cash,
                buying_power=account.buying_power,
                equity=account.equity
            )
            return account
        except AlpacaAPIError as e:
            self.log_exception("Failed to get account info", e)
            raise APIError(
                f"Alpaca API error: {str(e)}",
                status_code=getattr(e, 'status_code', None),
                correlation_id=self._correlation_id
            ) from e
        except Exception as e:
            self.log_exception("Unexpected error getting account info", e)
            raise APIError(
                f"Unexpected error: {str(e)}",
                correlation_id=self._correlation_id
            ) from e
    
    def place_market_order(
        self, 
        symbol: str, 
        qty: float, 
        side: OrderSide,
        client_order_id: Optional[str] = None,
    ) -> Any:
        """
        Place a market order with validation and error handling.
        
        Args:
            symbol: Stock symbol (validated)
            qty: Quantity (validated)
            side: Order side enum
        
        Returns:
            Order object from Alpaca API
        
        Raises:
            ExecutionError: If order placement fails
        """
        self.log_info(
            f"Placing market order: {side.value} {qty} shares of {symbol}",
            symbol=symbol,
            quantity=qty,
            side=side.value
        )
        
        try:
            # Acquire rate limiter before making API call
            if not self.rate_limiter.acquire(blocking=True, timeout=60.0):
                raise ExecutionError(
                    "Rate limiter timeout - too many requests",
                    correlation_id=self._correlation_id
                )
            
            # Convert our OrderSide enum to Alpaca's enum
            alpaca_side = AlpacaOrderSide.BUY if side == OrderSide.BUY else AlpacaOrderSide.SELL
            
            order_data = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=alpaca_side,
                time_in_force=TimeInForce.DAY,
                client_order_id=client_order_id or self._new_client_order_id(symbol, side.value),
            )
            
            order = self._submit_idempotent(order_data)
            
            self.log_info(
                f"Order placed successfully: {order.id}",
                order_id=order.id,
                symbol=symbol,
                quantity=qty,
                side=side.value
            )
            
            return order
            
        except DefiniteOrderRejection:
            raise
        except AlpacaAPIError as e:
            self.log_exception(f"Alpaca API error placing order for {symbol}", e)
            raise ExecutionError(
                f"Failed to place order: {str(e)}",
                correlation_id=self._correlation_id,
                details={
                    "symbol": symbol,
                    "quantity": qty,
                    "side": side.value,
                    "api_status_code": getattr(e, 'status_code', None)
                }
            ) from e
        except Exception as e:
            self.log_exception(f"Unexpected error placing order for {symbol}", e)
            raise ExecutionError(
                f"Unexpected error placing order: {str(e)}",
                correlation_id=self._correlation_id,
                details={"symbol": symbol, "quantity": qty, "side": side.value}
            ) from e
    
    def _new_client_order_id(self, symbol: str, purpose: str) -> str:
        """Alpaca client order ids are at most 48 characters."""
        return f"{purpose}-{symbol}-{uuid.uuid4().hex[:12]}"[:48]

    def _order_by_client_id(self, client_order_id: Optional[str]) -> Any:
        if not client_order_id:
            return None
        try:
            order = self.client.get_order_by_client_id(client_order_id)
        except Exception:
            return None
        order_id = getattr(order, "id", None)
        if not isinstance(order_id, (str, uuid.UUID)) or not order_id:
            return None
        return order

    def _ambiguous_submit_error(self, exc: Exception) -> bool:
        """True when the broker may have accepted the order despite the error."""
        if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
            return True
        status = getattr(exc, "status_code", None)
        if status is None and getattr(exc, "response", None) is not None:
            status = getattr(exc.response, "status_code", None)
        if status is not None:
            try:
                code = int(status)
            except (TypeError, ValueError):
                code = None
            if code == 429 or (code is not None and code >= 500):
                return True
            if code is not None and 400 <= code < 500:
                return False
        text = str(exc).lower()
        return any(word in text for word in ("timeout", "timed out", "connection", "temporarily"))

    def _submit_idempotent(self, order_data: Any) -> Any:
        """Submit once. A retry reuses the client order id and never creates a second order."""
        client_order_id = getattr(order_data, "client_order_id", None)
        try:
            return self.client.submit_order(order_data)
        except Exception as first_error:
            existing = self._order_by_client_id(client_order_id)
            if existing is not None:
                self.log_warning(
                    f"Submit failed for {client_order_id}, but the broker already has that order"
                )
                return existing
            if not client_order_id or not self._ambiguous_submit_error(first_error):
                status = getattr(first_error, "status_code", None)
                if status in {400, 401, 403, 404, 422} and "client_order_id" not in str(first_error).lower():
                    raise DefiniteOrderRejection(f"Failed to place order: {first_error}") from first_error
                raise
            self.log_warning(
                f"Ambiguous submit for {client_order_id}; retrying once with the same client order id"
            )
            try:
                return self.client.submit_order(order_data)
            except Exception:
                existing = self._order_by_client_id(client_order_id)
                if existing is not None:
                    return existing
                raise

    def _reference_price(self, symbol: str, side: OrderSide, max_age_seconds: Optional[float] = None) -> float:
        """Price a notional order from the data API. Missing quotes refuse the order."""
        if self._market_data_client is None:
            from alpaca.data.historical import StockHistoricalDataClient
            self._market_data_client = StockHistoricalDataClient(
                api_key=self.config.alpaca.api_key,
                secret_key=self.config.alpaca.secret_key,
            )
        session = getattr(self._market_data_client, "_session", None)
        if isinstance(session, Session) and not isinstance(session.get_adapter("https://"), BrokerHTTPAdapter):
            session.mount("https://", BrokerHTTPAdapter())
        from alpaca.data.requests import StockLatestQuoteRequest
        quotes = self._market_data_client.get_stock_latest_quote(
            StockLatestQuoteRequest(symbol_or_symbols=symbol)
        )
        quote = quotes.get(symbol) if isinstance(quotes, dict) else None
        if quote is None:
            raise ExecutionError(
                f"No quote for {symbol}; refusing to price a notional order",
                correlation_id=self._correlation_id,
            )
        if max_age_seconds is not None:
            stamp = getattr(quote, "timestamp", None)
            if not isinstance(stamp, datetime) or stamp.tzinfo is None:
                raise ExecutionError(f"Quote timestamp missing for {symbol}")
            age = (datetime.now(timezone.utc) - stamp).total_seconds()
            if not -5 <= age <= max_age_seconds:
                raise ExecutionError(f"Quote is outside the accepted age window for {symbol}")
        raw = quote.ask_price if side == OrderSide.BUY else quote.bid_price
        price = float(raw or 0)
        if price <= 0:
            raise ExecutionError(
                f"Unusable quote for {symbol}; refusing the order",
                correlation_id=self._correlation_id,
            )
        return price

    def get_open_orders(self, symbol: Optional[str] = None) -> list:
        """Return working broker orders. Raises if the broker cannot be read."""
        request = GetOrdersRequest(
            status=QueryOrderStatus.OPEN,
            symbols=[symbol] if symbol else None,
            limit=200,
        )
        orders = self.client.get_orders(filter=request)
        return list(orders or [])

    def get_closed_orders(self, symbol: str) -> list:
        """Recent closed orders for one symbol, including OTO stop legs.

        Raises if the broker cannot be read. Does not log account fields.
        """
        request = GetOrdersRequest(
            status=QueryOrderStatus.CLOSED,
            symbols=[symbol],
            limit=50,
            nested=True,
        )
        orders = self.client.get_orders(filter=request)
        return list(orders or [])

    def cancel_managed_entries(self) -> None:
        for order in self.get_open_orders():
            order_id = getattr(order, "client_order_id", "")
            if self._order_field(order, "side") == "buy" and isinstance(order_id, str) and order_id.startswith("entry-"):
                try:
                    self.client.cancel_order_by_id(order.id)
                    self.log_warning(f"Requested cancellation of halted entry {order.id}")
                except Exception:
                    self.logger.exception("Could not cancel halted entry %s", order.id)

    def has_working_order(self, symbol: str, side: Optional[OrderSide] = None) -> bool:
        """True when an order is already working. Unknown state is treated as working."""
        try:
            orders = self.get_open_orders(symbol)
        except Exception as e:
            self.log_warning(f"Could not read open orders for {symbol}: {e}. Assuming one is working.")
            return True
        for order in orders:
            order_side = getattr(order, "side", None)
            side_value = order_side.value if hasattr(order_side, "value") else str(order_side or "")
            if side is None or side_value.lower() == side.value.lower():
                return True
        return False

    def protective_stops(self, symbol: str) -> Optional[list]:
        """Resting protective stop sells, or None when open orders cannot be read."""
        try:
            orders = self.get_open_orders(symbol)
        except Exception as exc:
            self.log_warning(f"Could not read open orders for {symbol}: {exc}")
            return None
        return [order for order in orders if self._is_protective_stop(order)]

    def _filled_long_qty(self, symbol: str) -> Optional[float]:
        """Broker long quantity. None when the position cannot be read. Zero is flat."""
        try:
            positions = self.get_positions()
        except Exception as exc:
            self.log_warning(f"Could not read the {symbol} position: {exc}")
            return None
        for position in positions:
            if getattr(position, "symbol", None) != symbol:
                continue
            qty = _optional_float(getattr(position, "qty", None))
            if qty is None:
                return None
            return qty if qty > 0 else 0.0
        return 0.0

    @staticmethod
    def _stop_remaining(order: Any) -> float:
        qty = _optional_float(getattr(order, "qty", None)) or 0.0
        filled = _optional_float(getattr(order, "filled_qty", None)) or 0.0
        return max(qty - filled, 0.0)

    def _stops_cover(self, stops: list, qty: float, stop_price: float) -> bool:
        """True when resting stops sell exactly the filled long at or above stop_price."""
        remaining = 0.0
        for order in stops:
            price = _optional_float(getattr(order, "stop_price", None)) or 0.0
            if price < stop_price - 0.005:
                return False
            remaining += self._stop_remaining(order)
        return abs(remaining - qty) <= 1e-6

    def _wait_until_stops_gone(self, symbol: str, wait_seconds: float) -> bool:
        deadline = time.monotonic() + max(wait_seconds, 0.0)
        while True:
            try:
                remaining = [
                    order for order in self.get_open_orders(symbol) if self._is_protective_stop(order)
                ]
            except Exception as exc:
                self.log_warning(f"Could not confirm stop cancel for {symbol}: {exc}")
                return False
            if not remaining:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.25)

    def _cancel_protective_stops(self, symbol: str, stops: list, wait_seconds: float = 5.0) -> bool:
        """Cancel resting stops. False means at least one is still working."""
        for order in stops:
            try:
                self.client.cancel_order_by_id(order.id)
                self.log_info(f"Cancelling resting stop {order.id} for {symbol} to reconcile protection")
            except Exception as exc:
                self.log_warning(f"Cancel request for stop {order.id} on {symbol} failed: {exc}")
        return self._wait_until_stops_gone(symbol, wait_seconds)

    def ensure_protective_stop(self, symbol: str, qty: float, stop_price: float) -> bool:
        """Rest a GTC stop sell for the filled long quantity at ``stop_price``.

        The stop covers the broker's filled long and is never larger than that
        quantity, so it cannot open a short. A looser or wrong-sized stop is
        cancelled and replaced. If that stop will not cancel, no second sell
        is sent.
        """
        if qty <= 0 or stop_price <= 0:
            return False
        try:
            orders = self.get_open_orders(symbol)
        except Exception as exc:
            self.log_error(f"Cannot verify protection for {symbol}: {exc}")
            return False
        sells = [order for order in orders if self._order_field(order, "side") == "sell"]
        if any(not self._is_protective_stop(order) for order in sells):
            self.log_info(f"An exit is already working for {symbol}; not sending another sell")
            return False

        broker_qty = self._filled_long_qty(symbol)
        stops = [order for order in sells if self._is_protective_stop(order)]
        if broker_qty is None:
            # No confirmed fill. Do not cancel a working stop, and do not sell
            # more than the quantity the caller already reconciled.
            if stops:
                if self._stops_cover(stops, float(qty), stop_price):
                    return True
                self.log_error(
                    f"Not replacing the {symbol} stop without a confirmed filled quantity"
                )
                return False
            order_qty = float(qty)
            replaced = False
        elif broker_qty <= 0:
            if stops and not self._cancel_protective_stops(symbol, stops):
                self.log_error(
                    f"Protective stop for flat {symbol} will not cancel; not sending a second sell"
                )
                return False
            return True
        else:
            # Cover the filled long. A larger sell would open a short.
            order_qty = broker_qty
            if stops and self._stops_cover(stops, order_qty, stop_price):
                return True
            if stops and not self._cancel_protective_stops(symbol, stops):
                self.log_error(
                    f"Protective stop for {symbol} will not cancel; not sending a second sell"
                )
                return False
            replaced = bool(stops)

        if replaced:
            broker_qty = self._filled_long_qty(symbol)
            if broker_qty is None:
                self.log_error(f"Not replacing the {symbol} stop without a confirmed filled quantity")
                return False
            if broker_qty <= 0:
                return True
            order_qty = broker_qty
        if order_qty <= 0:
            return False
        submitted_qty = round(float(order_qty), 6)
        if submitted_qty > order_qty:
            submitted_qty = math.floor(order_qty * 1_000_000) / 1_000_000
        if submitted_qty <= 0:
            return False
        order_data = StopOrderRequest(
            symbol=symbol,
            qty=submitted_qty,
            side=AlpacaOrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            stop_price=round(float(stop_price), 2),
            client_order_id=self._new_client_order_id(symbol, "prot-stop"),
        )
        try:
            self._submit_idempotent(order_data)
            self.log_info(f"Resting stop for {symbol}: sell {submitted_qty} at ${stop_price:.2f}")
            return True
        except Exception as e:
            self.log_warning(f"Could not rest a stop for {symbol}: {e}")
            return False

    @staticmethod
    def _order_field(order: Any, *names: str) -> str:
        """Lower-case string value of the first present enum or string field."""
        for name in names:
            raw = getattr(order, name, None)
            if raw is None:
                continue
            value = raw.value if hasattr(raw, "value") else raw
            if isinstance(value, str) and value:
                return value.lower()
        return ""

    def _is_protective_stop(self, order: Any) -> bool:
        """A resting stop sell, as placed by ensure_protective_stop."""
        return (
            self._order_field(order, "side") == "sell"
            and self._order_field(order, "type", "order_type") in _PROTECTIVE_ORDER_TYPES
        )

    def release_for_exit(self, symbol: str, wait_seconds: float = 5.0) -> Optional[float]:
        """
        Make a position sellable and say how much of it can be sold.

        A resting protective stop holds the shares at the broker, so a market
        exit sent beside it is rejected. This cancels the stop sells for the
        symbol, waits for the broker to confirm, and then reads the position.

        Returns:
            The quantity the broker will let us sell.
            0.0 when there is nothing to do: the position is gone (the stop
            filled first), or a market or limit sell is already working.
            None when the state is unknown or a stop would not cancel. The
            caller must not send a sell in that case.
        """
        try:
            orders = self.get_open_orders(symbol)
        except Exception as e:
            self.log_warning(f"Could not read open orders for {symbol}: {e}. Not exiting blind.")
            return None

        sells = [o for o in orders if self._order_field(o, "side") == "sell"]
        stops = [o for o in sells if self._is_protective_stop(o)]
        if len(sells) > len(stops):
            self.log_info(f"An exit order is already working for {symbol}; not sending another")
            return 0.0

        for order in stops:
            try:
                self.client.cancel_order_by_id(order.id)
                self.log_info(f"Cancelling resting stop {order.id} for {symbol} ahead of an exit")
            except Exception as e:
                # It may have filled or been cancelled a moment ago. The poll below decides.
                self.log_warning(f"Cancel request for stop {order.id} on {symbol} failed: {e}")

        if stops:
            deadline = time.monotonic() + max(wait_seconds, 0.0)
            while True:
                try:
                    remaining = [
                        o for o in self.get_open_orders(symbol) if self._is_protective_stop(o)
                    ]
                except Exception as e:
                    self.log_warning(f"Could not confirm stop cancel for {symbol}: {e}")
                    return None
                if not remaining:
                    break
                if time.monotonic() >= deadline:
                    self.log_error(
                        f"Stop for {symbol} is still working after {wait_seconds:.0f}s; "
                        "leaving it in place and not sending an exit"
                    )
                    return None
                time.sleep(0.25)

        try:
            positions = self.get_positions()
        except Exception as e:
            self.log_error(
                f"Could not read the {symbol} position after releasing its stop: {e}. "
                "No exit sent; the next stop check rests a new stop."
            )
            return None

        for position in positions:
            if getattr(position, "symbol", None) != symbol:
                continue
            qty = _optional_float(getattr(position, "qty_available", None))
            if qty is None:
                qty = _optional_float(getattr(position, "qty", None))
            return max(qty or 0.0, 0.0)
        self.log_info(f"No {symbol} position at the broker; nothing to exit")
        return 0.0
    
    def submit_guarded_exit(self, symbol, quantity):
        """Serialize stop release and exact-quantity exit on this host."""
        symbol = validate_symbol(symbol)
        quantity = validate_quantity(quantity)
        path = Path(os.getenv("ENTRY_STATE_PATH", "state/entry_intents.sqlite3"))
        path.parent.mkdir(parents=True, exist_ok=True)
        mode = "paper" if self.config.alpaca.paper else "live"
        lock_path = path.with_name(f"{path.name}.{mode}.{symbol}.exit.lock")
        intent_path = lock_path.with_suffix(".intent")
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not self.client.get_clock().is_open:
                raise ExecutionError("Broker clock reports a closed session")
            if intent_path.exists():
                previous = self._order_by_client_id(intent_path.read_text().strip())
                status = self._order_field(previous, "status")
                if status not in {"filled", "canceled", "expired", "rejected", "replaced"}:
                    raise ExecutionError(f"Unresolved exit intent for {symbol}")
                intent_path.unlink()
            orders = self.get_open_orders(symbol)
            stops = [_optional_float(getattr(o, "stop_price", None)) for o in orders if self._is_protective_stop(o)]
            sellable = self.release_for_exit(symbol)
            if sellable is None:
                raise ExecutionError(f"Cannot establish sellable quantity for {symbol}")
            if sellable <= 0:
                return {}
            exit_qty = min(quantity, sellable)
            client_order_id = self._new_client_order_id(symbol, "exit")
            with intent_path.open("x") as intent:
                intent.write(client_order_id)
                intent.flush()
                os.fsync(intent.fileno())
            try:
                result = self.process({
                    "symbol": symbol, "quantity": exit_qty, "side": "sell",
                    "order_type": "market", "client_order_id": client_order_id,
                })
            except DefiniteOrderRejection:
                result = {"status": "rejected", "filled_qty": 0}

            if result["status"] in {"canceled", "expired", "rejected"} and not result["filled_qty"]:
                intent_path.unlink()
                old_stop = max((price for price in stops if price), default=None)
                if old_stop and not self.ensure_protective_stop(symbol, sellable, old_stop):
                    self.log_error(f"Exit rejected and stop restoration failed for {symbol}")
            return result

    def get_positions(self) -> List[Any]:
        """
        Get all open positions with error handling.
        
        Returns:
            List of position objects from Alpaca API
        
        Raises:
            APIError: If API call fails
        """
        try:
            # Acquire rate limiter before making API call
            if not self.rate_limiter.acquire(blocking=True, timeout=60.0):
                raise APIError(
                    "Rate limiter timeout - too many requests",
                    status_code=429,
                    correlation_id=self._correlation_id
                )
            
            self.log_debug("Fetching open positions")
            positions = self.client.get_all_positions()
            self.log_info(f"Retrieved {len(positions)} open positions")
            return positions
        except AlpacaAPIError as e:
            self.log_exception("Failed to get positions", e)
            raise APIError(
                f"Alpaca API error: {str(e)}",
                status_code=getattr(e, 'status_code', None),
                correlation_id=self._correlation_id
            ) from e
        except Exception as e:
            self.log_exception("Unexpected error getting positions", e)
            raise APIError(
                f"Unexpected error: {str(e)}",
                correlation_id=self._correlation_id
            ) from e
    
    def validate_fractional_support(self) -> bool:
        """
        Validate that fractional shares are actually supported.
        
        Config saying "yes" doesn't mean broker allows it!
        This must be a **non-trading** check at startup.
        
        IMPORTANT:
        A prior implementation submitted a small SPY market order in paper mode
        and then attempted to cancel it. At the market open (9:30 ET), such
        orders can fill instantly, creating unintended daily SPY positions.
        
        We now validate fractional capability without placing any orders by:
        - Checking account-level flags (when available)
        - Checking a known fractionable asset's metadata (when available)
        
        Returns:
            True if fractional shares work, False otherwise
        """
        if self._fractional_test_done:
            return self._fractional_supported
        
        self.log_info("🧪 Testing fractional shares support...")
        
        try:
            # Check account properties first
            account = self.get_account()
            
            # Alpaca-specific check
            if hasattr(account, 'fractional_trading'):
                if not account.fractional_trading:
                    self.log_error(
                        "🚫 Fractional shares NOT supported: "
                        "Account property 'fractional_trading' = False"
                    )
                    self._fractional_supported = False
                    self._fractional_test_done = True
                    return False

            # Asset-level metadata check (non-trading).
            # Many Alpaca accounts support fractional trading only for fractionable assets.
            # We use SPY as a safe, known liquid ETF.
            try:
                asset = self.client.get_asset("SPY")
                # alpaca-py Asset typically has `fractionable: bool`
                if hasattr(asset, "fractionable"):
                    if not bool(asset.fractionable):
                        self.log_error(
                            "🚫 Fractional shares NOT supported: Asset 'SPY' is not fractionable"
                        )
                        self._fractional_supported = False
                        self._fractional_test_done = True
                        return False
                else:
                    self.log_warning(
                        "⚠️  Could not confirm asset fractionability (missing 'fractionable' field). "
                        "Proceeding with best-effort assumption."
                    )
            except Exception as e:
                # If asset lookup fails, don't brick startup in paper mode.
                # Execution path will still safely fallback to whole shares if notional fails.
                self.log_warning(f"⚠️  Asset metadata check failed (non-fatal): {e}")

            self.log_info("✅ Fractional shares appear supported (non-trading validation)")
            self._fractional_supported = True
            self._fractional_test_done = True
            return True
        
        except Exception as e:
            self.log_error(f"🚫 Fractional support validation failed: {e}")
            self._fractional_supported = False
            self._fractional_test_done = True
            return False
    
    def check_symbol_liquidity(
        self,
        symbol: str,
        proposed_notional: float
    ) -> tuple[bool, str]:
        """
        Check if symbol has adequate liquidity for fractional trading.
        
        Avoid fractional shares on:
        - Low volume stocks (< 1M avg daily volume)
        - Very small notionals (< 1% of share price)
        
        Args:
            symbol: Stock symbol
            proposed_notional: Dollar amount of proposed order
        
        Returns:
            (approved: bool, reason: str)
        """
        try:
            import yfinance as yf
            
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period='5d')
            
            if hist.empty:
                return False, "No recent price data"
            
            # Check average volume
            avg_volume = hist['Volume'].mean()
            if avg_volume < 1_000_000:
                reason = (
                    f"Low liquidity: {symbol} avg volume = {avg_volume:,.0f} "
                    f"(< 1M). Fractional execution may be poor."
                )
                self.log_warning(f"⚠️  {reason}")
                return False, reason
            
            # Check if notional is reasonable relative to share price
            current_price = hist['Close'].iloc[-1]
            min_notional = current_price * 0.01  # At least 1% of share price
            
            if proposed_notional < min_notional:
                reason = (
                    f"Notional too small: ${proposed_notional:.2f} "
                    f"for {symbol} @ ${current_price:.2f} "
                    f"(< 1% of share price)"
                )
                self.log_warning(f"⚠️  {reason}")
                return False, reason
            
            self.log_debug(f"✅ {symbol} liquidity OK for fractional")
            return True, "Liquidity adequate"
            
        except Exception as e:
            self.log_warning(f"⚠️  Liquidity check failed for {symbol}: {e}")
            return False, f"Liquidity check failed: {e}"
    
    def place_order_with_fallback(
        self,
        symbol: str,
        qty: float,  # Can be fractional
        side: OrderSide,
        order_type: str = 'market',
        limit_price: Optional[float] = None,
        time_in_force: str = 'day'
    ) -> Optional[Any]:
        """
        Place order with automatic fallback from fractional to whole shares.
        
        Execution strategy:
        1. Try fractional (notional-based) if qty is fractional
        2. If fractional fails, fallback to whole shares (floor)
        3. If whole shares = 0, reject order
        
        Args:
            symbol: Stock symbol
            qty: Number of shares (can be fractional)
            side: OrderSide enum
            order_type: 'market' or 'limit'
            limit_price: Limit price (if order_type='limit')
            time_in_force: 'day', 'gtc', etc.
        
        Returns:
            Order object if successful, None if failed
        """
        qty = validate_quantity(qty)
        if side == OrderSide.SELL:
            return self.place_market_order(symbol, qty, side)
        is_fractional = (qty != int(qty))
        
        # Strategy 1: Try fractional if applicable
        if is_fractional:
            self.log_info(
                f"📊 Attempting fractional order: {symbol} {qty:.4f} shares ({side.value})"
            )
            
            # Check if fractional is supported
            if not self.validate_fractional_support():
                self.log_warning(
                    f"⚠️  Fractional not supported, will try whole shares"
                )
            else:
                # A missing quote refuses the order. Do not invent a price.
                try:
                    current_price = self._reference_price(symbol, side)
                except Exception as e:
                    self.log_error(f"Refusing fractional order for {symbol}: {e}")
                    return None

                notional = round(qty * current_price, 2)
                if notional <= 0:
                    self.log_error(f"Refusing fractional order for {symbol}: notional {notional}")
                    return None

                liquidity_ok, reason = self.check_symbol_liquidity(
                    symbol, notional
                )

                if not liquidity_ok:
                    self.log_warning(
                        f"⚠️  Skipping fractional due to liquidity: {reason}"
                    )
                else:
                    try:
                        alpaca_side = AlpacaOrderSide.BUY if side == OrderSide.BUY else AlpacaOrderSide.SELL
                        tif_map = {'day': AlpacaTimeInForce.DAY, 'gtc': AlpacaTimeInForce.GTC}
                        tif = tif_map.get(time_in_force.lower(), AlpacaTimeInForce.DAY)
                        client_order_id = self._new_client_order_id(symbol, "notional")

                        if order_type == 'market':
                            order_data = MarketOrderRequest(
                                symbol=symbol,
                                notional=notional,
                                side=alpaca_side,
                                time_in_force=tif,
                                client_order_id=client_order_id,
                            )
                        else:
                            order_data = LimitOrderRequest(
                                symbol=symbol,
                                notional=notional,
                                side=alpaca_side,
                                limit_price=limit_price or current_price,
                                time_in_force=tif,
                                client_order_id=client_order_id,
                            )

                        order = self._submit_idempotent(order_data)
                        self.log_info(
                            f"✅ Fractional order placed: {symbol} "
                            f"${notional:.2f} ({qty:.4f} shares)"
                        )
                        return order

                    except Exception as e:
                        existing = self._order_by_client_id(client_order_id)
                        if existing is not None:
                            return existing
                        if self._ambiguous_submit_error(e):
                            self.log_error(
                                f"Notional submit for {symbol} had an unknown outcome. "
                                f"Not sending a second order. {e}"
                            )
                            return None
                        self.log_warning(
                            f"⚠️  Fractional order rejected for {symbol}: {e}. "
                            f"Attempting whole share fallback..."
                        )
        
        # Strategy 2: Fallback to whole shares
        whole_shares = int(qty)
        
        if whole_shares == 0:
            self.log_error(
                f"🚫 Cannot place order: {symbol} qty too small "
                f"({qty:.4f} → {whole_shares} whole shares)"
            )
            return None
        
        # Use existing place_market_order for whole shares
        try:
            order = self.place_market_order(symbol, whole_shares, side)
            
            if is_fractional:
                self.log_info(
                    f"✅ Whole share fallback successful: {symbol} "
                    f"{whole_shares} shares (wanted {qty:.4f})"
                )
            
            return order
            
        except Exception as e:
            self.log_error(f"🚫 Order failed: {symbol} {side.value} {whole_shares} shares - {e}")
            return None
    
    def health_check(self) -> Dict[str, Any]:
        """Check agent health by attempting to get account info."""
        health = super().health_check()
        try:
            account = self.get_account()
            health.update({
                "account_accessible": True,
                "trading_mode": "paper" if self.config.alpaca.paper else "live",
                "buying_power": str(account.buying_power),
                "fractional_supported": self._fractional_supported,
                "fractional_tested": self._fractional_test_done
            })
        except Exception as e:
            health.update({
                "status": "unhealthy",
                "account_accessible": False,
                "error": str(e)
            })
        return health