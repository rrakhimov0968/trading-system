"""Verify next-open execution with isolated synthetic OHLC bars."""
import pandas as pd

from models.signal import SignalAction
from tests.backtest.backtest_engine import BacktestEngine


class OneEntry:
    lookback_period = 50

    def __init__(self, config):
        self.config = config

    def generate_signal(self, market_data):
        return SignalAction.BUY if len(market_data.bars) == 51 else SignalAction.HOLD


def test_signal_fill_uses_following_open():
    dates = pd.date_range("2025-01-01", periods=54, freq="B", tz="UTC")
    close = pd.DataFrame({"AAPL": 100.0}, index=dates)
    opening = close.copy()
    opening.iloc[51, 0] = 105.0
    engine = BacktestEngine(enable_risk_management=False, commission=0, slippage=0)
    engine.ohlc_data = {"close": close, "open": opening, "high": opening, "low": close}
    entries, exits = engine.generate_signals_from_strategy(OneEntry, close)
    assert not entries.iloc[50, 0]
    assert entries.iloc[51, 0]
    portfolio = engine.run_backtest(close, entries, exits)
    assert portfolio.orders.records_readable.iloc[0]["Price"] == 105.0


def test_trailing_stop_uses_prior_bar_peak_without_assuming_intrabar_order():
    dates = pd.date_range("2025-01-01", periods=55, freq="B", tz="UTC")
    close = pd.DataFrame({"AAPL": 100.0}, index=dates)
    high = close.copy()
    low = close.copy()
    high.iloc[51, 0] = 120.0
    # At the next bar the peak is known, so its low breaches the trailing stop.
    high.iloc[52, 0] = 112.0
    low.iloc[52, 0] = 99.0
    engine = BacktestEngine(enable_risk_management=True, commission=0, slippage=0)
    engine.ohlc_data = {"close": close, "open": close, "high": high, "low": low}
    _, exits = engine.generate_signals_from_strategy(
        OneEntry, close, strategy_config={"trailing_stop_pct": 0.10}
    )
    assert exits.index[exits["AAPL"]].tolist() == [dates[53]]


def test_walk_forward_uses_fold_ohlc_and_reports_incomplete_evaluation():
    from unittest.mock import Mock

    from tests.backtest.walk_forward import WalkForwardAnalyzer

    dates = pd.date_range("2025-01-01", periods=180, freq="B", tz="UTC")
    prices = pd.DataFrame({"AAPL": 100.0}, index=dates)
    engine = Mock(risk_free_rate=0.0, min_sharpe=0.5, max_drawdown_threshold=0.15)
    complete_ohlc = {"open": prices.copy()}
    engine.ohlc_data = complete_ohlc
    settings = {"stop_loss_pct": 0.05}

    def generate(strategy_class, fold, config):
        assert engine.ohlc_data["open"].index.equals(fold.index)
        if fold.index[0] == dates[0]:
            raise ValueError("Invalid first fold")
        return fold > 0, fold < 0

    engine.generate_signals_from_strategy.side_effect = generate
    portfolio = engine.run_backtest.return_value
    portfolio.total_return.return_value = 0.1
    portfolio.sharpe_ratio.return_value = 1.2
    portfolio.max_drawdown.return_value = -0.05
    result = WalkForwardAnalyzer(engine, n_splits=3).analyze(OneEntry, prices, settings)

    assert result["periods_tested"] == 2
    assert result["is_consistent"] is False
    assert all(call.kwargs["strategy_config"] == settings for call in engine.run_backtest.call_args_list)
    assert engine.ohlc_data is complete_ohlc
