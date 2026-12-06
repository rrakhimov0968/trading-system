-- SQL Queries for TradeHistory Database

-- View all trades (most recent first)
SELECT 
    timestamp,
    symbol,
    action,
    strategy_name,
    qty,
    price,
    fill_price,
    executed,
    order_id,
    error
FROM trade_history
ORDER BY timestamp DESC
LIMIT 50;

-- View today's trades
SELECT 
    timestamp,
    symbol,
    action,
    strategy_name,
    qty,
    price,
    fill_price,
    executed,
    order_id
FROM trade_history
WHERE DATE(timestamp) = DATE('now')
ORDER BY timestamp DESC;

-- View all executed trades (successful)
SELECT 
    timestamp,
    symbol,
    action,
    strategy_name,
    qty,
    price,
    fill_price,
    order_id
FROM trade_history
WHERE executed = 1
ORDER BY timestamp DESC;

-- View all BUY orders
SELECT 
    timestamp,
    symbol,
    strategy_name,
    qty,
    price,
    fill_price,
    executed,
    order_id
FROM trade_history
WHERE action = 'BUY'
ORDER BY timestamp DESC;

-- View all SELL orders
SELECT 
    timestamp,
    symbol,
    strategy_name,
    qty,
    price,
    fill_price,
    executed,
    order_id
FROM trade_history
WHERE action = 'SELL'
ORDER BY timestamp DESC;

-- Count trades by status
SELECT 
    executed,
    action,
    COUNT(*) as count
FROM trade_history
GROUP BY executed, action;

-- View trades by symbol
SELECT 
    symbol,
    action,
    COUNT(*) as trade_count,
    SUM(CASE WHEN executed = 1 THEN 1 ELSE 0 END) as executed_count,
    SUM(CASE WHEN action = 'BUY' AND executed = 1 THEN qty ELSE 0 END) as total_buy_qty,
    SUM(CASE WHEN action = 'SELL' AND executed = 1 THEN qty ELSE 0 END) as total_sell_qty
FROM trade_history
GROUP BY symbol, action
ORDER BY symbol, action;

-- View recent trades with full details
SELECT 
    timestamp,
    symbol,
    action,
    strategy_name,
    qty,
    price,
    fill_price,
    confidence,
    executed,
    order_id,
    error
FROM trade_history
ORDER BY timestamp DESC
LIMIT 20;

