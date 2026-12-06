# Trading System Architecture Summary

**Comprehensive overview of how the multi-agent trading system operates, from data collection to trade execution and monitoring.**

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Architecture Components](#architecture-components)
3. [Execution Flow](#execution-flow)
4. [Strategy System](#strategy-system)
5. [Stock Monitoring](#stock-monitoring)
6. [Signal Generation & Validation](#signal-generation--validation)
7. [Trade Execution](#trade-execution)
8. [Position Management & Exit Triggers](#position-management--exit-triggers)
9. [Data Storage](#data-storage)
10. [Data Access](#data-access)

---

## System Overview

### Core Philosophy
- **Deterministic-first**: All trading logic is hard-coded and reproducible
- **LLM-assisted**: LLMs (Groq, Claude, OpenAI) used only for interpretation and advisory, never for execution decisions
- **Multi-agent architecture**: Specialized agents handle distinct responsibilities
- **Safety-first**: Multiple layers of risk management and circuit breakers

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    ORCHESTRATOR                             │
│  (Continuous Loop / Event-Driven)                           │
└─────────────────────────────────────────────────────────────┘
                        │
        ┌───────────────┼───────────────┐
        │               │               │
        ▼               ▼               ▼
┌─────────────┐  ┌─────────────┐  ┌─────────────┐
│ Data Agent  │  │  Market     │  │  Position   │
│             │  │  Regime     │  │  Manager    │
│ (Market     │  │  Agent      │  │  (Stops)    │
│  Data)      │  │  (SPY>SMA)  │  │             │
└─────────────┘  └─────────────┘  └─────────────┘
        │
        ▼
┌─────────────────────────────────────────────┐
│          TRADING PIPELINE                   │
│                                             │
│  1. Strategy Agent    (Select strategy)     │
│  2. Quant Agent       (Validate signals)    │
│  3. Risk Agent        (Size positions)      │
│  4. Execution Agent   (Place orders)        │
│  5. Audit Agent       (Log results)         │
└─────────────────────────────────────────────┘
```

---

## Architecture Components

### 1. Orchestrator (Main Controller)

**Two Implementation Modes:**

#### A. Synchronous Orchestrator (`core/orchestrator.py`)
- Sequential pipeline execution
- Simple, easy to debug
- One iteration at a time

#### B. Async Orchestrator (`core/async_orchestrator.py`)
- Event-driven, non-blocking
- Uses event bus for agent communication
- Better for high-frequency monitoring

**Orchestrator Responsibilities:**
- Manages iteration loop (default: 60-second intervals)
- Coordinates all agents in sequence
- Checks market hours before trading
- Enforces circuit breaker (stops on repeated failures)
- Manages emergency stop mechanism
- Tracks iteration metrics

**Key Safety Checks (per iteration):**
1. Emergency stop file check
2. Circuit breaker status
3. Market hours validation
4. Account health validation
5. Position reconciliation with broker
6. Market regime check (SPY > SMA200)

---

### 2. Data Agent (`agents/data_agent.py`)

**Purpose:** Fetches and provides market data to all other agents

**Capabilities:**
- Multi-provider support: Alpaca, Polygon, Yahoo Finance
- Batch fetching: 1 API call for multiple symbols (Alpaca)
- Timeframe support: 1Min, 5Min, 15Min, 1Hour, 1Day
- Historical data: Configurable lookback periods (default: 252 days = 1 year)
- Rate limiting: Built-in protection against API limits
- Caching: In-memory cache to reduce API calls

**Data Provided:**
- OHLCV bars (Open, High, Low, Close, Volume)
- Quotes (bid/ask spreads)
- Trades (tick data)

**Integration:**
- Used by StrategyAgent for signal generation
- Used by QuantAgent for backtesting validation
- Used by PositionManager for stop-loss calculations
- Used by MarketRegimeAgent for SPY trend analysis

---

### 3. Strategy Agent (`agents/strategy_agent.py`)

**Purpose:** Analyzes market context and selects appropriate trading strategy

**How It Works:**

1. **Market Context Calculation:**
   - Calculates volatility, trends, volume ratios
   - Computes moving averages (MA20, MA50)
   - Determines market regime (high/low volatility, momentum)
   - Analyzes price position in range

2. **LLM Strategy Selection:**
   - Uses Groq LLM (llama-3.3-70b) to interpret context
   - LLM selects from **predefined strategy templates** (no invention)
   - Returns: strategy name, action (BUY/SELL/HOLD), confidence, reasoning

3. **Concrete Strategy Execution:**
   - Instantiates selected strategy from registry
   - Strategy generates deterministic signal using technical indicators
   - Returns `TradingSignal` with action, confidence, stop-loss, take-profit

**Available Strategies:**
- `TrendFollowing` - MA crossover (MA50/MA200)
- `MeanReversion` - RSI-based oversold/overbought
- `Breakout` - Donchian channel breakouts
- `MomentumRotation` - 6-month momentum
- `BollingerBands` - Mean reversion with trend filter
- `MovingAverageEnvelope` - MA envelope bands
- `RSI_OversoldOverbought` - RSI thresholds
- `SupportResistance` - Price level breaks
- `VolatilityBreakout` - ATR-based breakouts
- `RelativeStrength` - Performance vs benchmark
- `SectorRotation` - Momentum ranking
- `DualMomentum` - Absolute + relative momentum

**Output:** `List[TradingSignal]` - One signal per symbol

---

### 4. Quant Agent (`agents/quant_agent.py`)

**Purpose:** Validates signals using quantitative analysis (backtesting)

**Validation Process:**

1. **Backtest Signal:**
   - Runs quick backtest on signal's strategy
   - Calculates Sharpe ratio, max drawdown, win rate

2. **Threshold Checks:**
   - Sharpe ratio ≥ 0.8 (configurable)
   - Max drawdown ≤ 15% (configurable)
   - Win rate analysis

3. **Confidence Adjustment:**
   - Adjusts signal confidence based on backtest results
   - Can reject signals that don't meet thresholds
   - Optional LLM (Claude) for interpretation

**Output:** Validated/Rejected signals with adjusted confidence

---

### 5. Risk Agent (`agents/risk_agent.py`)

**Purpose:** Enforces risk rules and calculates position sizes

**Risk Rules (Hard-coded, unbreakable):**

1. **Maximum Risk Per Trade:**
   - Default: 2% of account equity
   - Configurable via `RISK_MAX_PER_TRADE`

2. **Daily Loss Limit:**
   - Default: 5% of account equity
   - Stops trading if daily loss exceeded

3. **Position Sizing:**
   - **Equal Weight Mode**: `account_value / num_symbols`
   - **Risk-Based Mode**: ATR-based sizing with stop-loss distance
   - Accounts for confidence: Higher confidence = larger position
   - Respects tier allocations (if tiered mode enabled)

4. **Minimum Confidence:**
   - Signals below threshold (default: 30%) are rejected

**Tiered Allocation (Optional):**
- Tier 1 (Index ETFs): 40% allocation
- Tier 2 (Sector ETFs): 30% allocation
- Tier 3 (Individual Stocks): 30% allocation
- Enforces exposure caps per tier

**Output:** Approved signals with position sizes (qty) calculated

---

### 6. Market Regime Agent (`agents/market_regime_agent.py`)

**Purpose:** System-level protection against unfavorable market conditions

**How It Works:**

1. **Regime Evaluation:**
   - Fetches SPY data
   - Calculates SPY vs SMA200
   - Determines if bull market (SPY > SMA200) or bear market

2. **Two Modes:**

   **A. Soft Mode (Default - Recommended):**
   - Bull market: `risk_scalar = 1.0` (full position sizing)
   - Bear market: `risk_scalar = 0.0-0.5` (scaled down positions)
   - **Never blocks trading** - just reduces position sizes
   - Strategies continue to work, but with less capital at risk

   **B. Strict Mode (Optional):**
   - Bull market: Full trading allowed
   - Bear market: **All trading blocked** (complete protection)

3. **Integration:**
   - Regime scalar applied during position sizing
   - Position value = base_value × regime_scalar
   - Logged with structured metadata

**Expected Impact:**
- Max drawdown ↓ 20-35%
- Sharpe ratio ↑ 0.4-0.8
- Prevents over-leveraging in 2008/2020 scenarios

---

### 7. Execution Agent (`agents/execution_agent.py`)

**Purpose:** Pure Python code - executes trades via Alpaca API

**Capabilities:**
- Market orders (immediate execution)
- Limit orders (future: pending implementation)
- Fractional shares support (validated at startup)
- Order status tracking
- Account information retrieval
- Position management

**Safety Features:**
- Input validation (symbol, quantity, side)
- Error handling with retry logic
- Fractional share capability check
- Liquidity checks

**Output:** Order ID, execution status, fill price

---

### 8. Position Manager (`core/position_manager.py`)

**Purpose:** "Hard brake" system - monitors open positions and triggers exits

**How It Works:**

1. **Runs Every Minute** (during market hours)
2. **Checks All Open Positions:**
   - Fetches positions from Alpaca
   - Gets entry price, current price, quantity
   - Retrieves strategy context from database

3. **Exit Triggers:**

   **A. Strategy-Specific Smart Exits:**
   - **TrendFollowing**: Exit if price < MA200 (trend broken)
   - **MeanReversion**: Exit if RSI > 70 (target reached) or new low (failure)
   - **Breakout**: Exit if price falls back into Donchian channel

   **B. Hard Stop-Loss (Safety):**
   - Calculates stop price using two methods:
     1. **Hard Stop**: `entry_price × (1 - 5%)` (max 5% loss)
     2. **ATR-Based Stop**: `entry_price - (strategy_multiplier × ATR)`
   - Uses the **less aggressive** (higher) stop
   - Strategy-specific ATR multipliers:
     - Trend Following: 3x ATR (wide stops)
     - Mean Reversion: 1.5x ATR (tight stops)
     - Breakout: 2x ATR
     - Others: 2.0x-2.5x ATR

4. **Execution:**
   - If stop triggered → Places market SELL order immediately
   - Logs reason for exit (strategy exit vs hard stop)
   - Updates database with exit trade

**Key Features:**
- Strategy-aware stop calculation
- Dual stop method (percentage + ATR)
- Runs independently of main pipeline
- Prevents holding losing positions

---

### 9. Order Tracker (`core/order_tracker.py`)

**Purpose:** Prevents duplicate orders and enforces daily limits

**Safety Mechanisms:**

1. **Order Cooldown:**
   - Default: 24 hours (1440 minutes) per symbol
   - Prevents multiple orders for same symbol per day

2. **Daily Order Limit:**
   - Default: 10 orders per day (configurable)
   - Hard cap on total orders

3. **Tracking:**
   - Records timestamp of last order per symbol
   - Tracks daily order count
   - Auto-resets at midnight

---

### 10. Signal Validation Pipeline (`core/signal_validation_pipeline.py`)

**Purpose:** Deterministic pipeline ensuring consistent risk checks

**Pipeline Order (Fixed):**

1. **Existing Position Check** - Skip if already holding
2. **Order Cooldown Check** - Skip if within cooldown period
3. **Daily Order Limit Check** - Skip if limit reached
4. **Signal Freshness Check** - Validate signal age (if scanner used)
5. **Tier Exposure Reservation** - Atomic reservation of tier capacity
6. **Position Sizing** - Calculate shares using live equity
7. **Final Validation** - Minimum notional, fractional share checks

**Benefits:**
- Same input → same output (deterministic)
- Structured logging with decision metadata
- Prevents race conditions (atomic operations)

---

### 11. Audit Agent (`agents/audit_agent.py`)

**Purpose:** Generates reports and audit trails

**Responsibilities:**
- Logs all trading activity
- Tracks performance metrics
- Generates iteration summaries
- Creates audit reports (LLM-generated narratives)
- Stores data in database

---

## Execution Flow

### Main Trading Loop (Synchronous Orchestrator)

```
START
  │
  ├─► Check Emergency Stop
  ├─► Check Circuit Breaker
  ├─► Check Market Hours
  ├─► Validate Account Health
  ├─► Reconcile Positions with Broker
  │
  ├─► STEP 1: Data Agent
  │     └─► Fetch market data for symbols
  │     └─► Batch fetch (1 API call for all symbols)
  │
  ├─► MARKET REGIME CHECK (NEW)
  │     └─► Evaluate SPY vs SMA200
  │     └─► Set risk_scalar (0.0-1.0)
  │     └─► Block trading if strict mode + bear market
  │
  ├─► STEP 2: Strategy Agent
  │     └─► Calculate market context per symbol
  │     └─► LLM selects strategy
  │     └─► Execute strategy → Generate signals
  │
  ├─► STEP 3: Quant Agent
  │     └─► Backtest each signal
  │     └─► Validate Sharpe/drawdown thresholds
  │     └─► Adjust confidence
  │
  ├─► STEP 4: Risk Agent
  │     └─► Validate risk rules
  │     └─► Calculate position sizes
  │     └─► Apply regime_scalar to sizing
  │     └─► Enforce tier allocations
  │
  ├─► STEP 5: Signal Validation Pipeline
  │     └─► Check existing positions
  │     └─► Check order cooldown
  │     └─► Check daily limit
  │     └─► Reserve tier exposure (atomic)
  │     └─► Final position size validation
  │
  ├─► STEP 6: Execution Agent
  │     └─► Place orders via Alpaca
  │     └─► Track order status
  │
  ├─► STEP 7: Audit Agent
  │     └─► Log to database
  │     └─► Generate report
  │
  └─► Wait for next iteration (60 seconds)
```

### Parallel Position Management Loop

```
START (Every Minute)
  │
  ├─► Fetch All Open Positions (Alpaca)
  ├─► For Each Position:
  │     │
  │     ├─► Check Strategy Exit Conditions
  │     │     └─► Trend broken?
  │     │     └─► Mean reversion complete?
  │     │     └─► Breakout failed?
  │     │
  │     ├─► Calculate Stop Price
  │     │     ├─► Hard stop (5% max loss)
  │     │     └─► ATR-based stop (strategy-aware)
  │     │
  │     ├─► Check if Stop Triggered
  │     │     └─► If yes: Execute SELL order
  │
  └─► Repeat every minute
```

---

## Strategy System

### Strategy Base Class (`core/strategies/base_strategy.py`)

All strategies inherit from `BaseStrategy`:

```python
class BaseStrategy(ABC):
    def generate_signal(self, market_data: MarketData) -> SignalAction:
        """
        Returns: BUY, SELL, or HOLD
        """
```

### Strategy Registry

Strategies are registered in `core/strategies/__init__.py`:

```python
STRATEGY_REGISTRY = {
    "MeanReversion": MeanReversion,
    "TrendFollowing": TrendFollowing,
    "BollingerBands": BollingerBandsReversion,
    # ... etc
}
```

### Example: Bollinger Bands Strategy

```python
class BollingerBandsReversion(BaseStrategy):
    def generate_signals(self, price_data: pd.Series):
        # Calculate indicators
        bb = vbt.BBANDS.run(price_data, window=20, alpha=2.0)
        ma200 = vbt.MA.run(price_data, window=200).ma
        atr = vbt.ATR.run(high, low, close, window=14).atr
        
        # Trend filter (only buy in uptrend)
        trend_ok = price_data > ma200
        
        # Entries: Price touches lower band + trend filter
        entries = (price_data <= bb.lower) & trend_ok
        
        # Exits: Price touches middle band
        exits = price_data >= bb.middle
        
        return entries, exits, atr
```

**Key Features:**
- Trend filter prevents buying in downtrends
- ATR calculated for risk sizing
- Deterministic: Same input → same output

---

## Stock Monitoring

### Two Monitoring Approaches

#### 1. Simple Mode (Traditional)

**Configuration:**
```bash
export SYMBOLS="SPY,QQQ,AAPL,GOOGL,NVDA"
export USE_SCANNER="false"
```

**How It Works:**
- Monitors fixed list of symbols from config
- Fetches data for all symbols every iteration
- Generates signals for all symbols

#### 2. Scanner-Driven Mode (Hybrid Scaling)

**Configuration:**
```bash
export USE_SCANNER="true"
export SCANNER_FILE="candidates.json"
```

**How It Works:**

1. **Daily Scanner (`scripts/daily_scanner.py`):**
   - Runs at 4:05 PM ET (before market close)
   - Scans 29 symbols across 3 tiers:
     - Tier 1: Index ETFs (SPY, QQQ, DIA, IWM)
     - Tier 2: Sector ETFs (XLK, XLF, XLV, XLE, XLY)
     - Tier 3: Individual stocks (AAPL, MSFT, GOOGL, etc.)
   - Identifies oversold opportunities (Z-score analysis)
   - Saves top 10 signals to `candidates.json`

2. **Focus Symbol Loading:**
   - Orchestrator loads symbols from `candidates.json`
   - **Always includes baseline symbols** (SPY, QQQ) for diversity
   - **Adds random control symbol** to prevent scanner bias
   - Results in ~10-12 symbols to monitor (instead of 29)

3. **Benefits:**
   - Reduces API calls (29 → 10-12 symbols)
   - Focuses on best opportunities
   - Maintains portfolio diversity

**Signal Validation:**
- Checks signal age (max 24 hours)
- Validates price gap (max 2% from scanner price)
- Prevents trading on stale signals

---

## Signal Generation & Validation

### Signal Lifecycle

```
1. Market Data Fetched
   └─► Strategy Agent receives MarketData per symbol
   
2. Market Context Calculated
   └─► Volatility, trends, volume ratios computed
   
3. LLM Strategy Selection
   └─► Groq interprets context
   └─► Selects from predefined strategies
   └─► Returns: strategy_name, action, confidence, reasoning
   
4. Concrete Strategy Execution
   └─► Strategy class instantiated
   └─► generate_signal() called with MarketData
   └─► Returns: BUY, SELL, or HOLD
   
5. Signal Object Created
   TradingSignal {
       symbol: str
       action: SignalAction (BUY/SELL/HOLD)
       strategy_name: str
       confidence: float (0.0-1.0)
       price: float
       stop_loss: float
       take_profit: float
       reasoning: str (LLM explanation)
       timestamp: datetime
   }
   
6. Quant Agent Validation
   └─► Quick backtest on strategy
   └─► Sharpe ratio check (≥ 0.8)
   └─► Drawdown check (≤ 15%)
   └─► Confidence adjustment
   
7. Risk Agent Validation
   └─► Risk rules check
   └─► Position sizing calculation
   └─► Regime scalar applied
   
8. Signal Validation Pipeline
   └─► Existing position check
   └─► Order cooldown check
   └─► Daily limit check
   └─► Tier exposure reservation
   └─► Final size validation
   
9. Approved Signal Ready
   └─► Signal has qty (shares) calculated
   └─► Passed all safety checks
   └─► Ready for execution
```

### Signal Rejection Reasons

Signals can be rejected at multiple stages:

1. **Strategy Agent:**
   - Insufficient data
   - LLM validation failure
   - Strategy returns HOLD

2. **Quant Agent:**
   - Sharpe ratio too low (< 0.8)
   - Max drawdown too high (> 15%)
   - Backtest failure

3. **Risk Agent:**
   - Exceeds max risk per trade (2%)
   - Below minimum confidence (30%)
   - Daily loss limit exceeded

4. **Signal Validation Pipeline:**
   - Already have position
   - Within cooldown period
   - Daily order limit reached
   - Signal too stale (scanner mode)
   - Price gap too large (scanner mode)
   - Tier exposure full
   - Position size too small (< $10 notional)

---

## Trade Execution

### Execution Flow

```
1. Approved Signal Received
   └─► Signal has symbol, action, qty, price
   
2. Execution Agent Validates
   └─► Symbol validation
   └─► Quantity validation
   └─► Order side validation
   
3. Order Request Created
   {
       "symbol": "AAPL",
       "quantity": 75,
       "side": "buy",
       "order_type": "market"
   }
   
4. Alpaca API Call
   └─► Place market order
   └─► Get order ID
   └─► Track status
   
5. Order Status Tracking
   └─► NEW → PENDING_FILL → FILLED
   └─► Fills tracked via Alpaca webhooks (future)
   
6. Trade Recorded in Database
   └─► TradeHistory table
   └─► Includes: order_id, fill_price, execution_time
```

### Position Sizing Calculation

**Equal Weight Mode (Default):**
```python
account_value = 100,000
num_symbols = 5
position_value = account_value / num_symbols  # $20,000 per symbol
regime_scalar = 0.75  # Bear market scaling
final_position_value = position_value * regime_scalar  # $15,000
shares = final_position_value / current_price
```

**Tiered Mode (Optional):**
```python
tier = "TIER1"  # Index ETFs
tier_allocation = 0.40  # 40% of account
tier_capital = account_value * tier_allocation  # $40,000
symbols_in_tier = 4
position_value = tier_capital / symbols_in_tier  # $10,000
# Then apply regime scalar, minimum notional checks, etc.
```

---

## Position Management & Exit Triggers

### Exit Trigger Types

#### 1. Strategy-Specific Smart Exits

**Triggered by PositionManager every minute:**

**TrendFollowing:**
- Exit if: `current_price < MA200`
- Reason: Trend broken, no longer in uptrend

**MeanReversion:**
- Exit if: `RSI > 70` (target reached)
- Exit if: `new_low < entry_low * 0.98` (failure)
- Reason: Mean reversion complete or failing

**Breakout:**
- Exit if: `price falls back into Donchian channel`
- Reason: Breakout failed, price back in range

#### 2. Hard Stop-Loss (Safety)

**Calculated using two methods, uses less aggressive (higher) stop:**

**Method 1: Hard Stop**
```
stop_price = entry_price × (1 - 0.05)  # Max 5% loss
```

**Method 2: ATR-Based Stop (Strategy-Aware)**
```
atr = calculate_atr(high, low, close, period=14)
strategy_multiplier = {
    "TrendFollowing": 3.0,      # Wide stops
    "MeanReversion": 1.5,       # Tight stops
    "Breakout": 2.0,
    # ... etc
}
stop_price = entry_price - (strategy_multiplier × atr)
```

**Final Stop:**
```
stop_price = max(hard_stop, atr_stop)  # Less aggressive
```

**Exit Execution:**
- If `current_price <= stop_price` → Place market SELL order immediately
- Log reason: "Hard stop loss" or "Strategy exit condition"
- Update database with exit trade

### Position Monitoring Frequency

- **Check Interval:** Every 60 seconds during market hours
- **Independence:** Runs separately from main trading pipeline
- **Execution:** Immediate market orders (no delays)

---

## Data Storage

### Database Schema

**SQLite Database:** `trading_system.db`

#### 1. TradeHistory Table

Stores all executed trades:

```sql
CREATE TABLE trade_history (
    id TEXT PRIMARY KEY,              -- Correlation ID
    symbol TEXT NOT NULL,
    action TEXT NOT NULL,             -- BUY, SELL
    strategy_name TEXT NOT NULL,
    qty INTEGER,
    price REAL NOT NULL,
    fill_price REAL,                  -- Actual execution price
    stop_loss REAL,
    take_profit REAL,
    risk_amount REAL,
    confidence REAL,
    timestamp DATETIME NOT NULL,
    execution_time DATETIME,
    order_id TEXT,
    executed BOOLEAN DEFAULT 0,
    error TEXT,
    sharpe REAL,                      -- From backtest
    drawdown REAL,                    -- From backtest
    expectancy REAL,                  -- From backtest
    reasoning TEXT,                   -- LLM explanation
    correlation_id TEXT
);
```

#### 2. EquityCurve Table

Tracks account equity over time:

```sql
CREATE TABLE equity_curve (
    id TEXT PRIMARY KEY,
    timestamp DATETIME NOT NULL,
    equity REAL NOT NULL,
    cash REAL,
    buying_power REAL,
    total_return REAL,
    daily_return REAL
);
```

#### 3. RiskMetrics Table

Tracks risk metrics per iteration:

```sql
CREATE TABLE risk_metrics (
    id TEXT PRIMARY KEY,
    timestamp DATETIME NOT NULL,
    total_positions INTEGER,
    total_exposure REAL,
    max_position_size REAL,
    portfolio_value REAL,
    daily_pnl REAL,
    total_pnl REAL,
    max_drawdown REAL,
    sharpe_ratio REAL,
    risk_per_trade REAL,
    daily_loss_limit REAL,
    current_daily_loss REAL
);
```

#### 4. BacktestResults Table

Stores backtest results for strategies:

```sql
CREATE TABLE backtest_results (
    id TEXT PRIMARY KEY,
    strategy_name TEXT NOT NULL,
    symbol TEXT NOT NULL,
    start_date DATETIME,
    end_date DATETIME,
    initial_cash REAL,
    final_value REAL,
    total_return REAL,
    sharpe_ratio REAL,
    max_drawdown REAL,
    win_rate REAL,
    total_trades INTEGER,
    timeframe TEXT,
    created_at DATETIME
);
```

### Data Persistence

**When Data is Saved:**

1. **After Trade Execution:**
   - TradeHistory record created
   - Execution time, fill price recorded
   - Order ID linked

2. **Every Iteration:**
   - EquityCurve snapshot
   - RiskMetrics snapshot
   - Iteration summary logged

3. **Position Exits:**
   - SELL trade record created
   - Exit reason recorded
   - Strategy context preserved

4. **Backtest Results:**
   - Saved to BacktestResults table
   - Also exported to CSV files in `backtest_results/`

---

## Data Access

### Query Tools

#### 1. Today's Trades (`query_todays_trades.py`)

```bash
# View all today's trades
python query_todays_trades.py

# Filter by action
python query_todays_trades.py --buys
python query_todays_trades.py --sells

# Filter by symbol
python query_todays_trades.py --symbol AAPL

# Include failed trades
python query_todays_trades.py --include-failed
```

**Output:**
- Timestamp, Action, Symbol, Strategy
- Quantity, Price, Fill Price, Amount
- Execution status, Order ID

#### 2. Recent Trades (`query_recent_trades.py`)

```bash
# Last 7 days (default)
python query_recent_trades.py

# Custom date range
python query_recent_trades.py --days 30

# Filter by symbol
python query_recent_trades.py --symbol AAPL --days 7
```

#### 3. Direct SQL Access

```bash
# Open SQLite shell
sqlite3 trading_system.db
```

**Useful Queries:**

```sql
-- Today's trades
SELECT * FROM trade_history 
WHERE date(timestamp) = date('now')
ORDER BY timestamp DESC;

-- Open positions (BUY without matching SELL)
SELECT symbol, SUM(qty) as total_qty, AVG(fill_price) as avg_price
FROM trade_history
WHERE action = 'BUY' AND executed = 1
GROUP BY symbol
HAVING total_qty > 0;

-- Trade summary by strategy
SELECT strategy_name, 
       COUNT(*) as total_trades,
       SUM(CASE WHEN executed = 1 THEN 1 ELSE 0 END) as executed_trades,
       SUM(CASE WHEN action = 'BUY' AND executed = 1 THEN qty * fill_price ELSE 0 END) as total_buy_amount
FROM trade_history
WHERE date(timestamp) = date('now')
GROUP BY strategy_name;

-- Equity curve (last 30 days)
SELECT * FROM equity_curve 
ORDER BY timestamp DESC 
LIMIT 30;

-- Risk metrics (last 10 iterations)
SELECT * FROM risk_metrics 
ORDER BY timestamp DESC 
LIMIT 10;
```

#### 4. Streamlit Dashboard (`monitoring.py`)

```bash
streamlit run monitoring.py
```

**Features:**
- Real-time position monitoring
- Trade history visualization
- Performance metrics charts
- Account status display
- Risk metrics dashboard
- Auto-refresh every 60 seconds

### Data Export

**Backtest Results:**
- CSV files in `backtest_results/` directory
- Format: `{strategy_name}_results.csv`
- Includes: symbol, total_return, sharpe, max_drawdown, win_rate

**Scanner Results:**
- JSON file: `candidates.json`
- Includes: symbols, prices, scores, metadata
- Backup files: `candidates_YYYYMMDD.json`

---

## Key Safety Mechanisms

### 1. Circuit Breaker
- Opens after 5 consecutive failures
- Stops trading for 5 minutes
- Prevents cascading failures

### 2. Emergency Stop
- Create `EMERGENCY_STOP` file to halt all trading
- Checked before every iteration
- No new orders placed while active

### 3. Order Deduplication
- 24-hour cooldown per symbol
- Prevents multiple orders per day
- Daily order limit (10 orders/day)

### 4. Position Reconciliation
- Daily check: System positions vs Alpaca positions
- Detects manual trades
- Syncs missing positions

### 5. Account Health Validation
- Checks equity drawdown (max 20%)
- Validates cash reserves (min 15%)
- Verifies buying power (no margin calls)

### 6. Market Regime Filter
- Soft mode: Scales positions in bear markets
- Strict mode: Blocks all trading in bear markets
- Prevents over-leveraging during crashes

### 7. Tier Exposure Tracking
- Atomic reservation/release of tier capacity
- Prevents tier exposure drift
- Enforces allocation limits

---

## Configuration

### Key Environment Variables

```bash
# Trading Mode
TRADING_MODE=PAPER  # or LIVE
USE_ASYNC_ORCHESTRATOR=true

# Symbols
SYMBOLS=SPY,QQQ,AAPL,GOOGL,NVDA
USE_SCANNER=false  # true = use daily scanner

# Market Regime
ENABLE_REGIME_FILTER=false
STRICT_REGIME=false  # false = soft scalar (recommended)

# Risk Management
RISK_MAX_PER_TRADE=0.02  # 2%
RISK_MAX_DAILY_LOSS=0.05  # 5%
MAX_ORDERS_PER_DAY=10

# Quant Validation
QUANT_MIN_SHARPE=0.8
QUANT_MAX_DRAWDOWN=0.15

# Position Manager
POSITION_MANAGER_HARD_STOP_LOSS_PCT=0.05  # 5%
POSITION_MANAGER_ATR_PERIOD=14

# Loop Configuration
LOOP_INTERVAL_SECONDS=60
```

---

## Summary

### System Strengths

✅ **Deterministic**: All trading logic is reproducible  
✅ **Safe**: Multiple layers of risk management  
✅ **Scalable**: Supports 5-29 symbols efficiently  
✅ **Flexible**: Multiple strategies, configurable risk rules  
✅ **Observable**: Comprehensive logging and database tracking  
✅ **Robust**: Circuit breakers, emergency stops, position reconciliation  

### Key Innovations

1. **Hybrid Stock Selection**: Scanner-driven focus with diversity enforcement
2. **Market Regime Agent**: System-level risk adjustment without choking strategies
3. **Strategy-Aware Stops**: ATR-based stops tailored to strategy type
4. **Tiered Allocation**: Portfolio-level position sizing with exposure caps
5. **Signal Validation Pipeline**: Deterministic risk checks in fixed order

---

**Last Updated:** 2025-01-06  
**Version:** 2.0 (Production-Grade Architecture)
