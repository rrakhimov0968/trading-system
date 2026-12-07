# Quick Start Guide - Running the Trading System

## ✅ Yes, you can just run `main.py`!

The system is ready to run with all today's changes. Here's what you need to know:

---

## 🚀 Running Paper Trading

### Simple Start (Default Configuration)
```bash
python3 main.py
```

This will:
- ✅ Use **paper trading** mode by default (safe!)
- ✅ Use async orchestrator (faster, event-driven)
- ✅ Apply all 7 critical fixes automatically
- ✅ Validate fractional shares support at startup
- ✅ Trade the S&P 100 (`TRADING_UNIVERSE=sp100`, the default)

### Required Environment Variables

**Minimum required:**
```bash
export ALPACA_API_KEY="your_key"
export ALPACA_SECRET_KEY="your_secret"
export ALPACA_PAPER="true"
export TRADING_MODE="paper"
```

`TRADING_UNIVERSE` defaults to `sp100`, so the cash session loads S&P 100 constituents instead of `AAPL,MSFT,GOOGL`. Set `TRADING_UNIVERSE=symbols` to use `SYMBOLS` (default `AAPL,MSFT,GOOGL`). Leave `USE_SCANNER` off. Do not set `ALLOW_LIVE_TRADING`.

**Recommended (for full features):**
```bash
# Trading mode
export TRADING_MODE="paper"
export ALPACA_PAPER="true"

# S&P 100 is the default universe. SYMBOLS applies only when this is "symbols".
export TRADING_UNIVERSE="sp100"

# Tiered allocation (optional - disabled by default)
export ENABLE_TIERED_ALLOCATION="false"  # Set to "true" to enable
export TIER1_ALLOCATION="0.40"
export TIER2_ALLOCATION="0.30"
export TIER3_ALLOCATION="0.30"

# Fractional shares (enabled by default)
export ENABLE_FRACTIONAL_SHARES="true"
export MIN_ORDER_NOTIONAL="10.0"

# Scanner (optional - disabled by default)
export USE_SCANNER="false"  # Set to "true" to use scanner
export BASELINE_SYMBOLS="SPY,QQQ"
```

---

`SYMBOLS` in the modes below is used only when `TRADING_UNIVERSE=symbols`. The default universe is the S&P 100.

## ⚙️ Configuration Modes

### Mode 1: Simple (No Tiered Allocation)
**Best for: Small accounts, testing**

```bash
export TRADING_MODE="paper"
export TRADING_UNIVERSE="symbols"
export SYMBOLS="SPY,QQQ,AAPL"
export ENABLE_TIERED_ALLOCATION="false"  # Disabled
export ENABLE_FRACTIONAL_SHARES="true"

python3 main.py
```

**What happens:**
- Uses simple equal-weight position sizing (from RiskAgent)
- All critical fixes active (atomic locking, validation, etc.)
- No tier exposure tracking (not needed)
- Works with any account size

### Mode 2: Tiered Allocation (Hybrid Scaling)
**Best for: Larger accounts, 29-symbol scaling**

```bash
export TRADING_MODE="paper"
export ENABLE_TIERED_ALLOCATION="true"
export TIER1_ALLOCATION="0.40"
export TIER2_ALLOCATION="0.30"
export TIER3_ALLOCATION="0.30"
export USE_SCANNER="true"  # Optional

python3 main.py
```

**What happens:**
- Uses tiered position sizing (40% Tier 1, 30% Tier 2, 30% Tier 3)
- Tier exposure tracking active (prevents drift)
- Signal freshness validation (if scanner enabled)
- Atomic locking for tier reservations
- Fractional shares support

**⚠️ Important:** Tier allocations must sum to 1.0 (validated at startup)

---

## 🧪 Backtesting Compatibility

### ✅ Yes, backtesting works with all changes!

**Backtesting is independent** and doesn't use:
- Tier exposure tracker
- Tiered position sizer
- Signal validation pipeline
- Scanner integration

**Backtesting uses:**
- `BacktestEngine` (separate from orchestrator)
- VectorBT for vectorized backtesting
- Its own position sizing logic
- Risk management (stop-loss, take-profit, trailing stops)

### Running Backtests

```bash
# Single strategy backtest
python3 scripts/backtest_sp500.py --strategy oversold_bounce --timeframe 1Hour

# All strategies across S&P 500
python3 scripts/backtest_all_strategies_sp500.py --timeframe 1Hour

# Specific symbol
python3 -c "
from tests.backtest.strategy_backtester import StrategyBacktester
from config.settings import get_config

config = get_config()
backtester = StrategyBacktester(config)
result = backtester.backtest('AAPL', 'oversold_bounce', timeframe='1Day')
print(result)
"
```

**Backtesting features:**
- ✅ All risk management (stop-loss, take-profit, trailing stops)
- ✅ Works with hourly, daily, and other timeframes
- ✅ Saves results to CSV and database
- ✅ Independent of live trading configuration

---

## 🔍 What Gets Applied Automatically

All these fixes are **always active** (no config needed):

1. ✅ **Deterministic Validation Pipeline** - Signals validated in strict order
2. ✅ **Atomic Tier Exposure** - Race condition prevention (if tiered allocation enabled)
3. ✅ **Live Account Value** - Position sizing uses current equity
4. ✅ **Config Validation** - Tier allocations validated at startup
5. ✅ **Scanner Diversity** - Baseline symbols always included (if scanner enabled)
6. ✅ **Fractional Share Check** - Validated at startup (fails fast if misconfigured)
7. ✅ **Structured Logging** - All decisions logged with metadata
8. ✅ **Double-Release Safeguard** - Detects and logs double-releases

---

## 🛑 Safety Features Active

These are always on:
- ✅ Order cooldown (24 hours per symbol)
- ✅ Daily order limit (10 orders per day)
- ✅ Account health validation
- ✅ Position reconciliation
- ✅ Emergency stop file (`EMERGENCY_STOP`)
- ✅ Circuit breaker (equity drop protection)

---

## 📊 Startup Sequence

When you run `main.py`, it will:

1. **Load configuration** from environment variables
2. **Validate tier allocations** (if tiered allocation enabled)
   - ❌ Fails fast if `tier1 + tier2 + tier3 != 1.0`
3. **Validate fractional shares** (if enabled)
   - ❌ Fails in live mode if broker doesn't support
   - ⚠️ Warns in paper mode but continues
4. **Initialize orchestrator** (sync or async)
5. **Start trading loop**

---

## 🐛 Troubleshooting

### Error: "Tier allocations must sum to 1.0"
**Fix:** Check your `TIER1_ALLOCATION + TIER2_ALLOCATION + TIER3_ALLOCATION = 1.0`

### Error: "Fractional shares enabled but broker doesn't support"
**Fix:** Set `ENABLE_FRACTIONAL_SHARES=false` or enable fractional trading in broker

### Warning: "Continuing in paper mode despite validation failure"
**Fix:** Check your Alpaca API credentials or fractional share settings

### System doesn't place orders
**Check:**
- Is market open? (system checks market hours)
- Are symbols in the watchlist?
- Check `EMERGENCY_STOP` file doesn't exist
- Check logs for rejection reasons

---

## 📝 Example: Full Paper Trading Setup

```bash
# Set environment variables
export ALPACA_API_KEY="your_paper_key"
export ALPACA_SECRET_KEY="your_paper_secret"
export ALPACA_PAPER="true"
export TRADING_MODE="paper"
# This example is an explicit list. Omit TRADING_UNIVERSE to trade the S&P 100.
export TRADING_UNIVERSE="symbols"
export SYMBOLS="SPY,QQQ,AAPL,GOOGL,NVDA"
export ENABLE_TIERED_ALLOCATION="false"
export ENABLE_FRACTIONAL_SHARES="true"

# Run
python3 main.py
```

This will:
- ✅ Start paper trading immediately
- ✅ Use all critical fixes
- ✅ Use simple equal-weight sizing (no tiers)
- ✅ Validate everything at startup
- ✅ Log all decisions

---

## 🎯 Quick Answers

**Q: Can I just run `main.py`?**
✅ Yes! Just set `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` and run it.

**Q: Will it work with today's changes?**
✅ Yes! All changes are integrated and active.

**Q: Do I need to configure tiers?**
❌ No. Tiered allocation is **optional** (disabled by default). Simple mode works fine.

**Q: Will backtesting work?**
✅ Yes! Backtesting is independent and works with all changes.

**Q: Is it safe for paper trading?**
✅ Yes! All safety checks are active by default.

---

## 📚 More Information

- **Test commands**: See `TEST_COMMANDS.md`
- **All commands**: See `COMMANDS_REFERENCE.md`
- **Critical fixes**: See `CRITICAL_FIXES_APPLIED.md`
