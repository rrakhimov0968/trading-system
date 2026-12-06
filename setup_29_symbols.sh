#!/bin/bash
# Setup script to enable 29-symbol hybrid trading
# Usage: source setup_29_symbols.sh

echo "🔧 Setting up 29-symbol hybrid trading configuration..."

# All 29 symbols from hybrid scaling analysis
export SYMBOLS="SPY,QQQ,DIA,IWM,XLK,XLF,XLV,XLE,XLY,AAPL,MSFT,GOOGL,AMZN,NVDA,META,TSLA,UNH,JPM,V,MA,LLY,WMT,HD,PG,XOM,CVX,JNJ,BAC,COST"

# Enable tiered allocation for hybrid scaling
export ENABLE_TIERED_ALLOCATION="true"
export TIER1_ALLOCATION="0.40"  # 40% for Index ETFs
export TIER2_ALLOCATION="0.30"  # 30% for Sector ETFs
export TIER3_ALLOCATION="0.30"  # 30% for Individual Stocks

# Fractional shares (required for smaller accounts)
export ENABLE_FRACTIONAL_SHARES="true"
export MIN_ORDER_NOTIONAL="10.0"

# Scanner (optional - set to true if you want scanner-driven selection)
export USE_SCANNER="false"  # Set to "true" to enable scanner
export BASELINE_SYMBOLS="SPY,QQQ"

# Trading mode
export TRADING_MODE="paper"

echo "✅ Configuration set:"
echo "   Symbols: $(echo $SYMBOLS | tr ',' ' ' | wc -w | xargs) symbols"
echo "   Tiered Allocation: $ENABLE_TIERED_ALLOCATION"
echo "   Scanner: $USE_SCANNER"
echo ""
echo "📋 Symbol breakdown:"
echo "   Tier 1 (Index ETFs): SPY, QQQ, DIA, IWM"
echo "   Tier 2 (Sector ETFs): XLK, XLF, XLV, XLE, XLY"
echo "   Tier 3 (Stocks): AAPL, MSFT, GOOGL, AMZN, NVDA, META, TSLA, UNH, JPM, V, MA, LLY, WMT, HD, PG, XOM, CVX, JNJ, BAC, COST"
echo ""
echo "🚀 Now run: python3 main.py"
