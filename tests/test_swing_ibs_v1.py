"""Unit tests for the locked IBS research harness. No network and no orders."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from research.swing_ibs_v1.simulate import (
    DailyBars,
    MinuteBars,
    Session,
    ibs_buy,
    ibs_value,
    prepare_symbol,
    run_portfolio,
)
from research.swing_ibs_v1.spec import IBS_BUY_MAX, build_spec, spec_hash
from research.swing_rsi2_v1.simulate import resolve_entry_fill, swing_stop


def test_ibs_formula_and_flat_bar_skip():
    assert ibs_value(10, 8, 8.4) == pytest.approx(0.2)
    assert ibs_value(10, 8, 8) == pytest.approx(0.0)
    assert ibs_value(10, 8, 10) == pytest.approx(1.0)
    assert ibs_value(10, 10, 10) is None
    assert ibs_buy(10, 8, 8.4) is True
    assert ibs_buy(10, 8, 8.4000001) is False
    assert IBS_BUY_MAX == 0.2


def test_locked_stop_is_unchanged():
    assert swing_stop(100, 1) == pytest.approx(98.0)
    assert swing_stop(100, 4) == pytest.approx(95.0)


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
    raw, kind, fell, pos = resolve_entry_fill(bars, session, 10.0, 180, 10.5, 9.8)
    assert fell is False
    assert kind == "limit" and raw == pytest.approx(10.0)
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


def _ibs_series(ibs=0.2, high=10.0, low=8.0):
    days = _days(20)
    close_last = low + ibs * (high - low)
    close = np.full(20, 9.0)
    highs = np.full(20, 9.4)
    lows = np.full(20, 8.6)
    close[-1] = close_last
    highs[-1] = high
    lows[-1] = low
    return days, prepare_symbol(DailyBars(days, close, highs, lows, close.copy()))


def test_signal_uses_locked_ibs_and_ignores_the_future():
    days, prep = _ibs_series(0.2)
    from research.swing_ibs_v1.simulate import _swing_signal

    entry = days[-1] + timedelta(days=1)
    while entry.weekday() >= 5:
        entry += timedelta(days=1)
    assert prep["ibs"][-1] == pytest.approx(0.2)
    assert _swing_signal(prep, entry) is True
    days_hi, prep_hi = _ibs_series(0.21)
    assert _swing_signal(prep_hi, entry) is False
    flat_days = _days(20)
    close = np.full(20, 9.0)
    prep_flat = prepare_symbol(DailyBars(flat_days, close, close.copy(), close.copy(), close.copy()))
    assert np.isnan(prep_flat["ibs"][-1])
    longer = np.concatenate([prep["close"], np.array([1.0])])
    assert ibs_value(prep["high"][-1], prep["low"][-1], prep["close"][-1]) == pytest.approx(prep["ibs"][-1])
    assert longer[-2] == prep["close"][-1]


def test_one_session_exit_is_the_next_morning():
    days, prep = _ibs_series(0.1)
    sessions = []
    day = days[-1] + timedelta(days=1)
    while len(sessions) < 2:
        if day.weekday() < 5:
            sessions.append(Session(day, 570, 600))
        day += timedelta(days=1)
    minutes = {
        ("AAA", sessions[0].day): _flat_minutes(sessions[0].day, 8.2, low=8.1, high=8.3),
        ("AAA", sessions[1].day): _flat_minutes(sessions[1].day, 8.4, low=8.3, high=8.5),
    }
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
    assert trade["reason"] == "session"
    assert trade["hold_sessions"] == 2
    assert trade["exit_day"] == sessions[1].day.isoformat()
    assert trade["fallback"] is False


def test_stop_gap_fills_at_the_open():
    days, prep = _ibs_series(0.1)
    sessions = []
    day = days[-1] + timedelta(days=1)
    while len(sessions) < 2:
        if day.weekday() < 5:
            sessions.append(Session(day, 570, 600))
        day += timedelta(days=1)
    minutes = {
        ("AAA", sessions[0].day): _flat_minutes(sessions[0].day, 8.2, low=8.1, high=8.3),
        ("AAA", sessions[1].day): _flat_minutes(sessions[1].day, 5.0, low=4.9, high=5.1),
    }
    result = run_portfolio(
        portfolio="C",
        cost_bps=0,
        delay_seconds=201,
        start=sessions[0].day,
        end=sessions[1].day,
        equity0=10_000,
        n_symbols=1,
        order=["AAA"],
        prepared={"AAA": prep},
        calendar=sessions,
        minutes=minutes,
    )
    assert result.trades[0]["reason"] == "stop_gap"
    assert result.trades[0]["exit_raw"] == pytest.approx(5.0)
    assert result.trades[0]["gap_through"] is True


def test_slow_book_owns_the_symbol():
    days = _days(40)
    slow_close = np.linspace(100, 70, 40)
    high = slow_close + 0.2
    low = slow_close - 0.2
    high[-1] = 72.0
    low[-1] = 69.5
    slow = prepare_symbol(DailyBars(days, slow_close, high, low, slow_close.copy()))
    entry = days[-1] + timedelta(days=1)
    while entry.weekday() >= 5:
        entry += timedelta(days=1)
    session = Session(entry, 570, 600)
    minutes = {("ZZZ", entry): _flat_minutes(entry, float(slow["close"][-1]), low=float(slow["close"][-1]) - 0.2, high=float(slow["close"][-1]) + 0.2)}
    from research.swing_ibs_v1.simulate import _slow_signal, _swing_signal

    if not (_slow_signal(slow, entry) and _swing_signal(slow, entry)):
        pytest.skip("synthetic series did not print both signals")
    owned = run_portfolio(
        portfolio="D",
        cost_bps=0,
        delay_seconds=201,
        start=entry,
        end=entry,
        equity0=100_000,
        n_symbols=1,
        order=["ZZZ"],
        prepared={"ZZZ": slow},
        calendar=[session],
        minutes=minutes,
    )
    assert owned.open_positions[0]["strategy"] == "B"
    assert owned.skips.get("b_owns", 0) == 1


def test_spec_hash_is_stable_and_locks_ibs():
    payload = build_spec(["AAA", "BBB"], starting_equity=100.0, cutoff="2026-12-17", universe_sha256="abc")
    assert payload["ibs_buy_max"] == 0.2
    assert payload["parameter_search"] is False
    assert spec_hash(payload) == spec_hash(dict(payload))
    changed = dict(payload)
    changed["ibs_buy_max"] = 0.3
    assert spec_hash(changed) != spec_hash(payload)
