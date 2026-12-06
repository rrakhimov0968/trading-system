"""Tests for Ollama integration, zero-key startup, separated cadence, and fixed safety/data/ML guards."""
from datetime import datetime, timedelta
from unittest.mock import Mock, patch
import numpy as np
import pandas as pd
import pytest

from agents.audit_agent import AuditAgent
from agents.strategy_agent import StrategyAgent
from config.settings import AlpacaConfig, AppConfig, DatabaseConfig, LLMConfig, LogLevel, TradingMode
from core.news_veto import NewsVetoChecker
from core.order_tracker import OrderTracker
from core.signal_schedule import SignalSchedule
from core.tier_exposure_tracker import TierExposureTracker
from core.tiered_position_sizer import TieredPositionSizer
from models.audit import IterationSummary
from models.signal import SignalAction, TradingSignal
from scripts.local_trainer import build_causal_features, purged_walk_forward_eval
from utils.database import DatabaseManager
from utils.local_llm import OllamaClient


def _base_config() -> AppConfig:
    return AppConfig(
        trading_mode=TradingMode.PAPER,
        log_level=LogLevel.INFO,
        alpaca=AlpacaConfig(api_key="k", secret_key="s", paper=True),
        anthropic=None,
        groq=None,
        ollama=None,
        database=DatabaseConfig(url="sqlite:///:memory:"),
        symbols=["AAPL", "MSFT"],
    )


def test_audit_agent_works_with_zero_api_keys():
    config = _base_config()
    agent = AuditAgent(config=config)
    assert agent.llm_provider == "none"

    summary = IterationSummary(
        iteration_number=1,
        timestamp=datetime.now(),
        symbols_processed=["AAPL"],
        signals_generated=1,
        signals_validated=1,
        signals_approved=1,
        signals_executed=1,
        execution_results=[],
        errors=[],
        duration_seconds=1.2,
    )
    report = agent.process(summary, [])
    assert "Iteration 1" in report.summary
    assert agent.health_check()["deterministic_mode"] is True


def test_audit_agent_uses_local_ollama_when_available():
    config = _base_config()
    config.ollama = LLMConfig(provider="ollama", api_key="", model="qwen2.5:14b", base_url="http://localhost:11434")

    with patch.object(OllamaClient, "is_available", return_value=True), \
         patch.object(OllamaClient, "chat", return_value="Ollama audit summary"):
        agent = AuditAgent(config=config)
        assert agent.llm_provider == "ollama"
        summary = IterationSummary(
            iteration_number=2,
            timestamp=datetime.now(),
            symbols_processed=["SPY"],
            signals_generated=1,
            signals_validated=1,
            signals_approved=1,
            signals_executed=0,
            execution_results=[],
            errors=[],
            duration_seconds=0.5,
        )
        report = agent.process(summary, [])
        assert report.summary == "Ollama audit summary"


def test_strategy_agent_defaults_to_deterministic_without_groq_key():
    config = _base_config()
    agent = StrategyAgent(config=config)
    assert agent.llm_provider == "deterministic"
    assert agent.health_check()["llm_provider"] == "deterministic"


def test_order_tracker_persists_across_restarts(tmp_path):
    state_file = tmp_path / "tracker.json"
    t1 = OrderTracker(cooldown_minutes=60, max_orders_per_day=2, state_path=str(state_file))
    t1.record_order("AAPL")
    t1.record_order("MSFT")

    # Simulate process restart with a fresh instance pointing at the same file
    t2 = OrderTracker(cooldown_minutes=60, max_orders_per_day=2, state_path=str(state_file))
    can_aapl, reason_aapl = t2.can_place_order("AAPL")
    assert can_aapl is False
    assert "Daily order limit" in reason_aapl or "Cooldown" in reason_aapl

    can_googl, reason_googl = t2.can_place_order("GOOGL")
    assert can_googl is False
    assert "Daily order limit" in reason_googl


def test_signal_schedule_runs_once_per_et_session(tmp_path):
    sched_file = tmp_path / "schedule.json"
    s1 = SignalSchedule(state_path=str(sched_file))
    assert s1.should_run_daily("2026-12-07") is True
    s1.mark_daily_run("2026-12-07")
    assert s1.should_run_daily("2026-12-07") is False

    # Persists across restart
    s2 = SignalSchedule(state_path=str(sched_file))
    assert s2.should_run_daily("2026-12-07") is False
    assert s2.should_run_daily("2026-12-08") is True


def test_tiered_sizer_applies_regime_scalar_before_cap():
    sizer = TieredPositionSizer(account_value=100_000.0, use_fractional=True)
    shares, meta = sizer.calculate_shares(
        symbol="SPY",
        current_price=100.0,
        tier="TIER1",
        account_value=100_000.0,
        regime_scalar=1.25,
    )
    assert shares is not None
    max_allowed = 100_000.0 * sizer.tier_configs["TIER1"].max_position_pct
    assert meta["position_notional"] <= max_allowed + 1e-6


def test_tiered_sizer_rejects_non_positive_price():
    sizer = TieredPositionSizer(account_value=100_000.0, use_fractional=True)
    shares, meta = sizer.calculate_shares("SPY", 0.0, "TIER1", account_value=100_000.0)
    assert shares is None
    assert meta["skipped"] is True


def test_tier_exposure_uses_gross_and_blocks_double_release():
    tracker = TierExposureTracker({"SPY": "TIER1", "QQQ": "TIER1"})
    short_pos = Mock(symbol="SPY", qty="-100", current_price="100.0")
    exposures = tracker.calculate_tier_exposure([short_pos], account_value=100_000.0)
    assert exposures["TIER1"].current_value == pytest.approx(10_000.0)

    ok, _ = tracker.reserve_exposure("TIER1", 5_000.0, exposures["TIER1"], 100_000.0, "QQQ")
    assert ok is True
    # Double-release of an unreserved symbol must NOT wipe QQQ's reservation
    tracker.release_exposure("TIER1", 5_000.0, "SPY")
    assert tracker._reserved_exposures["TIER1"] == pytest.approx(5_000.0)


def test_fifo_open_positions_ignores_closed_historical_lots():
    config = _base_config()
    db = DatabaseManager(config=config)
    t0 = datetime(2026, 1, 1, 10, 0)
    t1 = datetime(2026, 1, 2, 10, 0)
    t2 = datetime(2026, 1, 5, 10, 0)

    from models.audit import ExecutionResult

    # Round trip: buy 10 @ 100, sell 10 @ 110, then open fresh 5 @ 200
    for ts, action, qty, price, oid in [
        (t0, SignalAction.BUY, 10, 100.0, "o1"),
        (t1, SignalAction.SELL, 10, 110.0, "o2"),
        (t2, SignalAction.BUY, 5, 200.0, "o3"),
    ]:
        sig = TradingSignal(
            symbol="AAPL",
            action=action,
            strategy_name="TrendFollowing",
            confidence=0.8,
            price=price,
            qty=qty,
            timestamp=ts,
        )
        res = ExecutionResult(signal=sig, order_id=oid, executed=True, fill_price=price, execution_time=ts)
        db.log_trade(sig, execution_result=res)

    open_pos = db.get_open_positions_with_strategy()
    assert len(open_pos) == 1
    assert open_pos[0]["qty"] == pytest.approx(5.0)
    assert open_pos[0]["entry_price"] == pytest.approx(200.0)


def test_news_veto_blocks_on_binary_event():
    config = _base_config()
    fake_ollama = Mock(spec=OllamaClient)
    fake_ollama.is_available.return_value = True
    fake_ollama.chat.return_value = '{"veto": true, "event_type": "earnings", "reason": "Earnings after bell today"}'

    checker = NewsVetoChecker(config=config, ollama_client=fake_ollama)
    with patch.object(checker, "fetch_recent_headlines", return_value=["AAPL reports Q4 earnings after close today"]):
        result = checker.check("AAPL")
        assert result.veto is True
        assert result.event_type == "earnings"


def test_local_trainer_purged_walk_forward_runs_cleanly():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", periods=400, freq="B")
    close = pd.Series(100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.012, size=len(dates))), index=dates)
    df = pd.DataFrame(
        {
            "open": close * (1.0 + rng.normal(0, 0.002, size=len(dates))),
            "high": close * (1.0 + np.abs(rng.normal(0, 0.006, size=len(dates)))),
            "low": close * (1.0 - np.abs(rng.normal(0, 0.006, size=len(dates)))),
            "close": close,
            "volume": rng.integers(1_000_000, 5_000_000, size=len(dates)),
        },
        index=dates,
    )
    feats = build_causal_features(df, horizon=5, cost_bps=15.0)
    assert len(feats) > 150
    result = purged_walk_forward_eval(feats, n_splits=4, purge_bars=5, prob_threshold=0.55)
    assert "baseline_oos" in result
    assert "challenger_oos" in result
    assert isinstance(result["promote_recommended"], bool)


def test_protective_stop_uses_unique_client_order_ids():
    from agents.execution_agent import ExecutionAgent

    agent = ExecutionAgent.__new__(ExecutionAgent)
    agent.client = Mock()
    agent._correlation_id = "test"
    agent.log_info = lambda *a, **k: None
    agent.log_warning = lambda *a, **k: None
    agent.get_open_orders = Mock(return_value=[])
    agent._submit_idempotent = Mock(return_value=Mock(id="s1"))

    assert agent.ensure_protective_stop("AAPL", 5.0, 140.0) is True
    assert agent.ensure_protective_stop("AAPL", 5.0, 140.0) is True
    id1 = agent._submit_idempotent.call_args_list[0].args[0].client_order_id
    id2 = agent._submit_idempotent.call_args_list[1].args[0].client_order_id
    assert id1 != id2


@pytest.mark.parametrize("feed, available, output", [
    (None, True, '{"veto": false}'),
    (["headline"], False, '{"veto": false}'),
    (["headline"], True, '{"veto": "false"}'),
    (["headline"], True, "{malformed"),
])
def test_required_news_veto_blocks_on_unavailable_or_invalid_inputs(mock_config, feed, available, output):
    model = Mock()
    model.is_available.return_value = available
    model.chat.return_value = output
    checker = NewsVetoChecker(config=mock_config, ollama_client=model)
    checker.fetch_recent_headlines = Mock(return_value=feed)
    assert checker.check("AAPL").veto is True
