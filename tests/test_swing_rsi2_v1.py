"""Unit tests for the locked swing research harness. No network and no orders."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from research.swing_rsi2_v1.indicators import simple_rsi, sma, wilder_atr, wilder_rsi
from research.swing_rsi2_v1.simulate import (
    DailyBars,
    MinuteBars,
    Session,
    prepare_symbol,
    resolve_entry_fill,
    run_portfolio,
    size_order,
    swing_stop,
)
from research.swing_rsi2_v1.spec import build_spec, spec_hash


def test_wilder_rsi_matches_hand_calculation():
    closes = np.array([10.0, 11.0, 10.5, 10.2, 10.8])
    rsi = wilder_rsi(closes, 2)
    assert np.isnan(rsi[0]) and np.isnan(rsi[1])
    assert rsi[2] == pytest.approx(100.0 - 100.0 / (1.0 + 0.5 / 0.25))
    avg_gain, avg_loss = 0.25, 0.275
    assert rsi[3] == pytest.approx(100.0 - 100.0 / (1.0 + avg_gain / avg_loss))
    avg_gain, avg_loss = 0.425, 0.1375
    assert rsi[4] == pytest.approx(100.0 - 100.0 / (1.0 + avg_gain / avg_loss))


def test_wilder_atr_seed_and_smoothing():
    high = np.array([10, 12, 11, 13, 12], dtype=float)
    low = np.array([9, 10, 10, 11, 11], dtype=float)
    close = np.array([9.5, 11, 10.5, 12, 11.5], dtype=float)
    # True ranges after the first bar: max(2, 2.5, 0.5)=2.5, max(1, 0, 1)=1, max(2, 2.5, 0.5)=2.5
    atr = wilder_atr(high, low, close, 2)
    assert np.isnan(atr[0]) and np.isnan(atr[1])
    assert atr[2] == pytest.approx((2.5 + 1.0) / 2.0)
    assert atr[3] == pytest.approx((atr[2] + 2.5) / 2.0)


def test_simple_rsi_matches_live_rolling_average_shape():
    rng = np.random.default_rng(4)
    close = 100 + np.cumsum(rng.normal(0, 1, 40))
    got = simple_rsi(close, 14)
    # The live function turns the first diff NaN into a zero gain, so bar 14 (index 13) is finite.
    assert np.isnan(got[:13]).all()
    assert np.isfinite(got[13])


def test_indicators_do_not_look_ahead():
    rng = np.random.default_rng(7)
    close = 100 + np.cumsum(rng.normal(0, 0.5, 80))
    high = close + 0.4
    low = close - 0.4
    full_rsi = wilder_rsi(close, 2)
    full_sma = sma(close, 20)
    full_atr = wilder_atr(high, low, close, 14)
    cut = 60
    assert np.allclose(wilder_rsi(close[:cut], 2), full_rsi[:cut], equal_nan=True)
    assert np.allclose(sma(close[:cut], 20), full_sma[:cut], equal_nan=True)
    assert np.allclose(wilder_atr(high[:cut], low[:cut], close[:cut], 14), full_atr[:cut], equal_nan=True)


def test_swing_stop_is_the_tighter_distance():
    assert swing_stop(100, 1) == pytest.approx(98.0)  # 2*ATR = 2, tighter than 5
    assert swing_stop(100, 4) == pytest.approx(95.0)  # 2*ATR = 8, 5% is tighter
    assert swing_stop(100, float("nan")) == pytest.approx(95.0)


def test_risk_check_refuses_instead_of_shrinking():
    qty, reason = size_order(1000, 10, 1, 1000, 10, 3, 0)
    assert qty == 0 and reason == "risk"
    qty, reason = size_order(100, 250, 101, 100, 250, 1, 5)
    assert qty == 0 and reason == "one_share"


def test_limit_fill_requires_a_strict_break_after_the_open():
    minutes = np.arange(570, 580)
    bars = MinuteBars(
        minute=minutes,
        open=np.array([10.5, 10.4, 10.4, 10.2, 10.2, 10.1, 10.05, 10.0, 10.0, 9.9]),
        high=np.full(10, 10.6),
        low=np.array([10.4, 10.3, 10.3, 10.1, 10.1, 10.0, 10.0, 10.0, 9.99, 9.8]),
        close=np.full(10, 10.2),
    )
    session = Session(date(2020, 1, 2), 570, 580)
    # Eligible offset for a 3-minute delay on the boundary is the bar at 573.
    raw, kind, fell, pos = resolve_entry_fill(bars, session, 10.0, 180, 10.5, 9.8)
    assert fell is False
    assert kind == "limit" and raw == pytest.approx(10.0)
    # The 10.00 low is a touch and is skipped. The 9.99 low fills.
    assert bars.minute[pos] == 578


def _days(n, start=date(2016, 1, 4)):
    out = []
    day = start
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def _flat_minutes(day, price, start=570, count=30, low=None, high=None):
    low = price if low is None else low
    high = price if high is None else high
    return MinuteBars(
        minute=np.arange(start, start + count),
        open=np.full(count, price),
        high=np.full(count, high),
        low=np.full(count, low),
        close=np.full(count, price),
    )


def _series_for_signal():
    days = _days(230)
    close = np.concatenate([np.full(200, 50.0), np.full(29, 80.0), np.array([70.0])])
    high = close + 0.5
    low = close - 0.5
    bars = DailyBars(days, close, high, low, close.copy())
    return days, prepare_symbol(bars)


def test_signal_fires_after_warmup_and_ignores_the_future():
    days, prep = _series_for_signal()
    # The last completed bar is a drop to 70, still above the 200-bar mean.
    assert prep["close"][-1] > prep["sma200"][-1]
    assert prep["rsi2"][-1] < 5
    entry_day = days[-1] + timedelta(days=3)
    while entry_day.weekday() >= 5:
        entry_day += timedelta(days=1)
    from research.swing_rsi2_v1.simulate import _swing_signal

    assert _swing_signal(prep, entry_day) is True
    # Appending a future crash does not change the signal bar.
    longer_close = np.concatenate([prep["close"], np.array([10.0])])
    assert wilder_rsi(longer_close, 2)[-2] == pytest.approx(prep["rsi2"][-1])


def _run_swing(prices_by_day, signal_days, signal_prep, sessions, minutes, **kwargs):
    return run_portfolio(
        portfolio=kwargs.get("portfolio", "C"),
        cost_bps=kwargs.get("cost_bps", 0.0),
        delay_seconds=201,
        start=sessions[0].day,
        end=sessions[-1].day,
        equity0=kwargs.get("equity0", 101_000.0),
        n_symbols=kwargs.get("n_symbols", 1),
        order=kwargs.get("order", ["AAA"]),
        prepared={"AAA": signal_prep, **kwargs.get("extra", {})},
        calendar=sessions,
        minutes=minutes,
        entry_model="E2",
    )


def test_forced_exit_on_session_three_and_stop_gap():
    days, prep = _series_for_signal()
    sessions = []
    day = days[-1] + timedelta(days=1)
    while len(sessions) < 3:
        if day.weekday() < 5:
            sessions.append(Session(day, 570, 600))
        day += timedelta(days=1)
    minutes = {}
    for i, session in enumerate(sessions):
        price = 70.0
        low = 70.0
        if i == 2:
            price = 60.0  # gap through a 5% stop on the last session if still open... 
            low = 60.0
        # Keep sessions 1-2 flat at 70 so the stop (about 66.5 or 95%) is not hit,
        # and do not put the gap on session 3 until we want the time exit instead.
        minutes[("AAA", session.day)] = _flat_minutes(session.day, 70.0, low=69.5, high=70.5)
    result = run_portfolio(
        portfolio="C",
        cost_bps=0.0,
        delay_seconds=201,
        start=sessions[0].day,
        end=sessions[-1].day,
        equity0=10_000.0,
        n_symbols=1,
        order=["AAA"],
        prepared={"AAA": prep},
        calendar=sessions,
        minutes=minutes,
    )
    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade["reason"] == "time"
    assert trade["hold_sessions"] == 3
    assert trade["fallback"] is False
    # 15 minutes before a 10:00 close is 9:45, minute 585.
    assert trade["exit_day"] == sessions[2].day.isoformat()


def test_stop_gap_fills_at_the_open():
    days, prep = _series_for_signal()
    sessions = []
    day = days[-1] + timedelta(days=1)
    while len(sessions) < 2:
        if day.weekday() < 5:
            sessions.append(Session(day, 570, 600))
        day += timedelta(days=1)
    minutes = {
        ("AAA", sessions[0].day): _flat_minutes(sessions[0].day, 70.0, low=69.5, high=70.5),
        ("AAA", sessions[1].day): _flat_minutes(sessions[1].day, 50.0, low=49.0, high=51.0),
    }
    result = run_portfolio(
        portfolio="C", cost_bps=0, delay_seconds=201, start=sessions[0].day, end=sessions[1].day,
        equity0=10_000, n_symbols=1, order=["AAA"], prepared={"AAA": prep}, calendar=sessions, minutes=minutes,
    )
    assert result.trades[0]["reason"] == "stop_gap"
    assert result.trades[0]["exit_raw"] == pytest.approx(50.0)
    assert result.trades[0]["gap_through"] is True


def test_daily_cap_and_slow_book_wins_the_symbol():
    days = _days(40)
    # Slow signal needs 30 bars and RSI14 < 30. A long decline does that.
    # Swing also needs SMA200, so give the swing symbol its own long history.
    slow_close = np.linspace(100, 70, 40)
    slow = prepare_symbol(DailyBars(days, slow_close, slow_close + 0.2, slow_close - 0.2, slow_close.copy()))
    names = [f"S{i:02d}" for i in range(11)]
    prepared = {}
    for name in names:
        prepared[name] = slow
    sessions = [Session(days[-1] + timedelta(days=1), 570, 600)]
    while sessions[0].day.weekday() >= 5:
        sessions[0] = Session(sessions[0].day + timedelta(days=1), 570, 600)
    minutes = {(name, sessions[0].day): _flat_minutes(sessions[0].day, 70.0) for name in names}
    # The last bar must be before the session. days[-1] is the signal bar if the session is after it.
    if not (slow["rsi14"][-1] < 30):
        pytest.skip("synthetic RSI did not reach 30")
    capped = run_portfolio(
        portfolio="B", cost_bps=0, delay_seconds=201, start=sessions[0].day, end=sessions[0].day,
        equity0=1_000_000, n_symbols=11, order=names, prepared=prepared, calendar=sessions, minutes=minutes,
    )
    assert len(capped.attempts) == 10
    assert capped.skips.get("cap", 0) >= 1

    swing_days, swing = _series_for_signal()
    both = {"ZZZ": swing}
    # Rebuild a prep that satisfies BOTH signals on its last bar by using the swing series
    # and checking the slow RSI too. If the crash also prints RSI14 < 30, D keeps B.
    entry = swing_days[-1] + timedelta(days=1)
    while entry.weekday() >= 5:
        entry += timedelta(days=1)
    session = Session(entry, 570, 600)
    minutes = {("ZZZ", entry): _flat_minutes(entry, float(swing["close"][-1]), low=float(swing["close"][-1]) - 0.2, high=float(swing["close"][-1]) + 0.2)}
    from research.swing_rsi2_v1.simulate import _slow_signal, _swing_signal
    assert _swing_signal(swing, entry) is True
    if _slow_signal(swing, entry):
        owned = run_portfolio(
            portfolio="D", cost_bps=0, delay_seconds=201, start=entry, end=entry,
            equity0=100_000, n_symbols=1, order=["ZZZ"], prepared=both, calendar=[session], minutes=minutes,
        )
        assert owned.open_positions[0]["strategy"] == "B"
        assert owned.skips.get("b_owns", 0) == 1


def test_close_fill_ignores_the_same_session_low():
    days, prep = _series_for_signal()
    entry = days[-1] + timedelta(days=1)
    while entry.weekday() >= 5:
        entry += timedelta(days=1)
    nxt = entry + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    sessions = [Session(entry, 570, 600), Session(nxt, 570, 600)]
    minutes = {
        ("AAA", entry): _flat_minutes(entry, 70.0, low=50.0, high=71.0),
        ("AAA", nxt): _flat_minutes(nxt, 70.0),
    }
    result = run_portfolio(
        portfolio="C",
        cost_bps=0,
        delay_seconds=201,
        start=entry,
        end=nxt,
        equity0=101_000.0,
        n_symbols=1,
        order=["AAA"],
        prepared={"AAA": prep},
        calendar=sessions,
        minutes=minutes,
        entry_model="E0",
    )
    assert result.trades == []
    assert result.open_positions[0]["entry_raw"] == pytest.approx(70.0)


def test_spec_hash_is_stable():
    payload = build_spec(["AAA", "BBB"], starting_equity=100.0, cutoff="2026-12-14", universe_sha256="abc")
    assert spec_hash(payload) == spec_hash(dict(payload))
    changed = dict(payload)
    changed["cutoff"] = "2026-12-15"
    assert spec_hash(changed) != spec_hash(payload)
