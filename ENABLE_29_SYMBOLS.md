# Enable 29-Symbol Trading

## Quick Setup (2 Options)

### Option 1: Set Environment Variable (Recommended)

```bash
export SYMBOLS="SPY,QQQ,DIA,IWM,XLK,XLF,XLV,XLE,XLY,AAPL,MSFT,GOOGL,AMZN,NVDA,META,TSLA,UNH,JPM,V,MA,LLY,WMT,HD,PG,XOM,CVX,JNJ,BAC,COST"

# Optional: Enable tiered allocation
export ENABLE_TIERED_ALLOCATION="true"
export TIER1_ALLOCATION="0.40"
export TIER2_ALLOCATION="0.30"
export TIER3_ALLOCATION="0.30"

# Run
python3 main.py
```

### Option 2: Use Setup Script

```bash
# Make executable (first time only)
chmod +x setup_29_symbols.sh

# Source it to set environment variables
source setup_29_symbols.sh

# Run
python3 main.py
```

## Current Issue

Your system is using the default symbols from environment variable:
```
SYMBOLS="AAPL,MSFT,GOOGL,SPY,QQQ"  # Only 5 symbols
```

You need to override this with all 29 symbols.

## Symbol Breakdown

**Tier 1 (Index ETFs) - 4 symbols:**
- SPY, QQQ, DIA, IWM

**Tier 2 (Sector ETFs) - 5 symbols:**
- XLK, XLF, XLV, XLE, XLY

**Tier 3 (Individual Stocks) - 20 symbols:**
- AAPL, MSFT, GOOGL, AMZN, NVDA, META, TSLA, UNH, JPM, V, MA, LLY, WMT, HD, PG, XOM, CVX, JNJ, BAC, COST

## With or Without Tiered Allocation?

### Simple Mode (No Tiers)
```bash
export SYMBOLS="SPY,QQQ,DIA,IWM,XLK,XLF,XLV,XLE,XLY,AAPL,MSFT,GOOGL,AMZN,NVDA,META,TSLA,UNH,JPM,V,MA,LLY,WMT,HD,PG,XOM,CVX,JNJ,BAC,COST"
export ENABLE_TIERED_ALLOCATION="false"  # Disabled
python3 main.py
```
- Uses equal-weight position sizing (from RiskAgent)
- All 29 symbols monitored
- Simpler, good for testing

### Tiered Mode (Recommended for 29 symbols)
```bash
export SYMBOLS="SPY,QQQ,DIA,IWM,XLK,XLF,XLV,XLE,XLY,AAPL,MSFT,GOOGL,AMZN,NVDA,META,TSLA,UNH,JPM,V,MA,LLY,WMT,HD,PG,XOM,CVX,JNJ,BAC,COST"
export ENABLE_TIERED_ALLOCATION="true"
export TIER1_ALLOCATION="0.40"
export TIER2_ALLOCATION="0.30"
export TIER3_ALLOCATION="0.30"
python3 main.py
```
- Uses tiered position sizing (40/30/30 split)
- Tier exposure tracking prevents drift
- Better for larger accounts

## Verify It's Working

After starting, check the logs. You should see:
```
Symbols: SPY, QQQ, DIA, IWM, XLK, XLF, XLV, XLE, XLY, AAPL, MSFT, GOOGL, ...
```
(29 symbols total)

## Permanent Setup

Add to your `~/.bashrc` or `~/.zshrc`:
```bash
# Trading System - 29 Symbol Configuration
export SYMBOLS="SPY,QQQ,DIA,IWM,XLK,XLF,XLV,XLE,XLY,AAPL,MSFT,GOOGL,AMZN,NVDA,META,TSLA,UNH,JPM,V,MA,LLY,WMT,HD,PG,XOM,CVX,JNJ,BAC,COST"
export ENABLE_TIERED_ALLOCATION="true"
export TIER1_ALLOCATION="0.40"
export TIER2_ALLOCATION="0.30"
export TIER3_ALLOCATION="0.30"
```

Then reload:
```bash
source ~/.bashrc  # or source ~/.zshrc
```
