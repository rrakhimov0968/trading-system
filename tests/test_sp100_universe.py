"""S&P 100 constituent load and Alpaca bar chunking."""
from datetime import datetime
from unittest.mock import Mock, patch

import pytest

from agents.data_agent import (
    ALPACA_MAX_BARS_PER_REQUEST,
    DataAgent,
    alpaca_fetch_bounds,
    chunk_symbols_for_bar_cap,
)
from config.settings import AppConfig, DataProvider, DataProviderConfig
from core.orchestrator_integration import symbols_for_session
from core.universe import (
    load_sp100_constituents,
    load_sp100_snapshot,
    parse_sp100_wikitext,
    resolve_trading_universe,
)


def _tickers(count):
    symbols = []
    index = 0
    while len(symbols) < count:
        symbol = chr(65 + (index // 26) % 26) + chr(65 + index % 26)
        index += 1
        if symbol not in symbols:
            symbols.append(symbol)
    return symbols


def _constituents_wikitext(symbols):
    lines = [
        "{{as of|2026|09|21}}",
        '{| class="wikitable sortable" id="constituents"',
        "|-",
        "! Symbol",
        "! Name",
        "! Sector",
    ]
    for symbol in symbols:
        cell = symbol
        if symbol == "BRK.B":
            cell = "BRK.B <!-- DO NOT CHANGE THIS TICKER TO BRK-B. -->"
        lines.extend(["|-", "| " + cell, "| [[Name]]", "| Sector"])
    lines.append("|}")
    return "\n".join(lines)


def _paper_env(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "test-key")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "test-secret")
    monkeypatch.setenv("ALPACA_PAPER", "true")
    monkeypatch.setenv("TRADING_MODE", "paper")
    monkeypatch.setenv("ENABLE_TIERED_ALLOCATION", "false")
    monkeypatch.delenv("ALLOW_LIVE_TRADING", raising=False)


def _alpaca_agent(mock_config, get_stock_bars):
    mock_config.data_provider = DataProviderConfig(
        provider=DataProvider.ALPACA,
        api_key="test_key",
        rate_limit_per_minute=200,
    )
    acquires = {"sync": 0, "async": 0}

    def acquire(*args, **kwargs):
        acquires["sync"] += 1
        return True

    async def acquire_async(*args, **kwargs):
        acquires["async"] += 1
        return True

    with patch("agents.data_agent.StockHistoricalDataClient") as client_cls:
        client_cls.return_value.get_stock_bars.side_effect = get_stock_bars
        agent = DataAgent(config=mock_config)
    agent.rate_limiter.acquire = acquire
    agent.rate_limiter.acquire_async = acquire_async
    return agent, acquires


def _bar():
    bar = Mock()
    bar.timestamp = datetime(2024, 6, 3)
    bar.open = 10.0
    bar.high = 12.0
    bar.low = 9.0
    bar.close = 11.0
    bar.volume = 1000
    return bar


def test_daily_limit_requests_756_bars_and_chunks_under_the_cap():
    _start, _end, request_limit = alpaca_fetch_bounds(None, None, 252, "1Day")
    assert request_limit == 252 * 3

    symbols = _tickers(101)
    chunks = chunk_symbols_for_bar_cap(symbols, request_limit)
    assert [len(chunk) for chunk in chunks] == [13, 13, 13, 13, 13, 13, 13, 10]
    assert all(len(chunk) * request_limit <= ALPACA_MAX_BARS_PER_REQUEST for chunk in chunks)
    assert chunk_symbols_for_bar_cap(["AAPL", "MSFT", "GOOGL"], request_limit) == [
        ["AAPL", "MSFT", "GOOGL"]
    ]
    assert [len(chunk) for chunk in chunk_symbols_for_bar_cap(_tickers(14), request_limit)] == [13, 1]


def test_snapshot_is_the_maintained_sp100_list():
    symbols = load_sp100_snapshot()
    assert len(symbols) == 101
    assert symbols[0] == "AAPL"
    assert "BRK.B" in symbols
    assert "GOOG" in symbols and "GOOGL" in symbols
    assert "SPY" not in symbols and "QQQ" not in symbols
    assert parse_sp100_wikitext(_constituents_wikitext(symbols)) == symbols


def test_wikipedia_failure_uses_the_snapshot(monkeypatch):
    import requests

    monkeypatch.setattr(requests, "get", Mock(side_effect=RuntimeError("offline")))
    assert load_sp100_constituents() == load_sp100_snapshot()


def test_wikipedia_response_replaces_the_snapshot(monkeypatch):
    import requests

    symbols = load_sp100_snapshot()
    response = Mock()
    response.raise_for_status = Mock()
    response.json = Mock(return_value={"parse": {"wikitext": {"*": _constituents_wikitext(symbols)}}})
    monkeypatch.setattr(requests, "get", Mock(return_value=response))
    assert load_sp100_constituents() == symbols


def test_default_universe_replaces_the_three_names(monkeypatch):
    _paper_env(monkeypatch)
    monkeypatch.delenv("TRADING_UNIVERSE", raising=False)
    monkeypatch.setenv("SYMBOLS", "AAPL,MSFT,GOOGL")
    monkeypatch.setattr(
        "core.universe.load_sp100_constituents",
        lambda: ["AAA", "BBB", "CCC"],
    )
    universe, symbols = resolve_trading_universe()
    config = AppConfig.from_env()
    assert universe == "sp100"
    assert symbols == ["AAA", "BBB", "CCC"]
    assert config.trading_universe == "sp100"
    assert config.symbols == ["AAA", "BBB", "CCC"]
    assert config.symbols != ["AAPL", "MSFT", "GOOGL"]


def test_symbols_universe_keeps_the_three_name_default(monkeypatch):
    _paper_env(monkeypatch)
    monkeypatch.setenv("TRADING_UNIVERSE", "symbols")
    monkeypatch.delenv("SYMBOLS", raising=False)

    def fail_load():
        raise AssertionError("S&P 100 loader ran for the symbols universe")

    monkeypatch.setattr("core.universe.load_sp100_constituents", fail_load)
    config = AppConfig.from_env()
    assert config.trading_universe == "symbols"
    assert config.symbols == ["AAPL", "MSFT", "GOOGL"]


def test_symbols_universe_uses_an_explicit_list(monkeypatch):
    _paper_env(monkeypatch)
    monkeypatch.setenv("TRADING_UNIVERSE", "symbols")
    monkeypatch.setenv("SYMBOLS", "ibm, nvda")
    config = AppConfig.from_env()
    assert config.symbols == ["IBM", "NVDA"]


def test_sp100_session_does_not_apply_the_scanner(mock_config, tmp_path):
    scanner = tmp_path / "candidates.json"
    scanner.write_text('{"symbols": ["SPY", "QQQ", "AAPL"]}', encoding="utf-8")
    mock_config.trading_universe = "sp100"
    mock_config.symbols = ["AAPL", "MSFT", "XOM"]
    mock_config.use_scanner = True
    mock_config.baseline_symbols = ["SPY", "QQQ"]
    mock_config.scanner_file = str(scanner)
    assert symbols_for_session(mock_config) == ["AAPL", "MSFT", "XOM"]


def test_symbols_universe_keeps_configured_names_when_scanner_is_off(mock_config):
    mock_config.trading_universe = "symbols"
    mock_config.symbols = ["AAPL", "MSFT", "GOOGL"]
    mock_config.use_scanner = False
    mock_config.baseline_symbols = ["SPY", "QQQ"]
    assert symbols_for_session(mock_config) == ["AAPL", "MSFT", "GOOGL"]


@pytest.mark.asyncio
async def test_async_alpaca_fetch_is_one_token_per_chunk(mock_config, monkeypatch):
    calls = []

    def get_stock_bars(request):
        symbols = list(request.symbol_or_symbols)
        calls.append((symbols, request.limit))
        return {symbol: [_bar()] for symbol in symbols}

    agent, acquires = _alpaca_agent(mock_config, get_stock_bars)
    monkeypatch.setattr(DataAgent, "_validate_market_data", lambda *args, **kwargs: True)

    symbols = _tickers(30)
    results = await agent.process_async(symbols, timeframe="1Day", limit=252)

    assert acquires["sync"] == 3
    assert acquires["async"] == 0
    assert len(calls) == 3
    assert sorted(symbol for chunk, _limit in calls for symbol in chunk) == sorted(symbols)
    for chunk, limit in calls:
        assert len(chunk) <= 13
        assert limit == 756 * len(chunk)
        assert limit <= ALPACA_MAX_BARS_PER_REQUEST
    assert set(results) == set(symbols)

    calls.clear()
    three = await agent.process_async(["AAPL", "MSFT", "GOOGL"], timeframe="1Day", limit=252)
    assert list(three) == ["AAPL", "MSFT", "GOOGL"] or set(three) == {"AAPL", "MSFT", "GOOGL"}
    assert len(calls) == 1
    assert calls[0][1] == 756 * 3
    assert acquires["sync"] == 4


@pytest.mark.asyncio
async def test_single_symbol_async_takes_one_token(mock_config, monkeypatch):
    calls = []

    def get_stock_bars(request):
        symbols = list(request.symbol_or_symbols)
        calls.append(symbols)
        return {symbol: [_bar()] for symbol in symbols}

    agent, acquires = _alpaca_agent(mock_config, get_stock_bars)
    monkeypatch.setattr(DataAgent, "_validate_market_data", lambda *args, **kwargs: True)
    result = await agent.process_async(["AAPL"], timeframe="1Day", limit=252)
    assert "AAPL" in result
    assert acquires["sync"] == 1
    assert acquires["async"] == 0
    assert calls == [["AAPL"]]


def test_cached_chunk_does_not_take_a_token(mock_config, monkeypatch):
    calls = []

    def get_stock_bars(request):
        symbols = list(request.symbol_or_symbols)
        calls.append(symbols)
        return {symbol: [_bar()] for symbol in symbols}

    agent, acquires = _alpaca_agent(mock_config, get_stock_bars)
    monkeypatch.setattr(DataAgent, "_validate_market_data", lambda *args, **kwargs: True)
    start = datetime(2024, 1, 1)
    end = datetime(2024, 6, 1)
    symbols = _tickers(30)
    first = agent._fetch_alpaca_batch(symbols, "1Day", start, end, 252)
    assert set(first) == set(symbols)
    assert acquires["sync"] == 3
    acquires["sync"] = 0
    calls.clear()
    second = agent._fetch_alpaca_batch(symbols, "1Day", start, end, 252)
    assert set(second) == set(symbols)
    assert acquires["sync"] == 0
    assert calls == []
