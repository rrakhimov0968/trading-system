"""Unit tests for the locked Double 7s research harness. No network and no orders."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from research.swing_d7_v1.simulate import (
    DailyBars,
    MinuteBars,
    Session,
    highest_close,
    lowest_close,
    prepare_symbol,
    run_portfolio,
)
from research.swing_d7_v1.spec import LOOKBACK, WARMUP_CLOSES, build_spec, spec_hash
from research.swing_rsi2_v1.simulate import resolve_entry_fill, swing_stop


def test_lowest_and_highest_close_include_ties_and_lock_lookback():
    close = np.array([3.0, 2.0, 2.0, 2.5, 4.0, 4.0])
    assert lowest_close(close, 1, lookback=2) is True
    assert lowest_close(close, 2, lookback=2) is True
    assert lowest_close(close, 3, lookback=2) is False
    assert highest_close(close, 4, lookback=2) is True
    assert highest_close(close, 5, lookback=2) is True
    assert LOOKBACK == 7
    assert WARMUP_CLOSES == 200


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


def _next_weekday(day):
    nxt = day + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


def _pullback_series(n=220, start_px=50.0, step=0.25):
    """Uptrend, then a 7-session low that stays above SMA(200)."""
    days = _days(n)
    close = start_px + step * np.arange(n)
    close[-1] = close[-2] - 1.5
    high = close + 0.2
    low = close - 0.2
    return days, prepare_symbol(DailyBars(days, close.copy(), high, low, close.copy()))


def test_signal_requires_sma200_and_a_7_session_low():
    days, prep = _pullback_series()
    from research.swing_d7_v1.simulate import _swing_signal

    entry = _next_weekday(days[-1])
    assert prep["low7"][-1]
    assert prep["close"][-1] > prep["sma200"][-1]
    assert _swing_signal(prep, entry) is True
    recovered = prep["close"].copy()
    recovered[-1] = recovered[-2] + 2.0
    prep_up = prepare_symbol(DailyBars(days, recovered, recovered + 0.2, recovered - 0.2, recovered.copy()))
    assert _swing_signal(prep_up, entry) is False
    longer = np.concatenate([prep["close"], np.array([1.0])])
    assert lowest_close(prep["close"], len(prep["close"]) - 1) == bool(prep["low7"][-1])
    assert longer[-2] == prep["close"][-1]


def test_high7_exit_is_the_next_morning():
    days, prep = _pullback_series()
    sessions = []
    day = _next_weekday(days[-1])
    while len(sessions) < 2:
        if day.weekday() < 5:
            sessions.append(Session(day, 570, 600))
        day += timedelta(days=1)
    entry_close = float(np.max(prep["close"][-7:])) + 1.0
    exit_close = entry_close + 0.5
    extra_days = days + [sessions[0].day, sessions[1].day]
    extra_close = np.concatenate([prep["close"], np.array([entry_close, exit_close])])
    prep = prepare_symbol(
        DailyBars(extra_days, extra_close.copy(), extra_close + 0.2, extra_close - 0.2, extra_close.copy())
    )
    minutes = {
        ("AAA", sessions[0].day): _flat_minutes(sessions[0].day, entry_close, low=entry_close - 0.1, high=entry_close + 0.1),
        ("AAA", sessions[1].day): _flat_minutes(sessions[1].day, exit_close, low=exit_close - 0.1, high=exit_close + 0.1),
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
    assert trade["reason"] == "high7"
    assert trade["hold_sessions"] == 2
    assert trade["exit_day"] == sessions[1].day.isoformat()
    assert trade["fallback"] is False


def test_time_exit_on_the_third_session():
    days, prep = _pullback_series()
    sessions = []
    day = _next_weekday(days[-1])
    while len(sessions) < 3:
        if day.weekday() < 5:
            sessions.append(Session(day, 570, 600))
        day += timedelta(days=1)
    last = float(prep["close"][-1])
    extra_close = np.concatenate([prep["close"], np.array([last - 0.2, last - 0.4, last - 0.6])])
    extra_days = days + [session.day for session in sessions]
    prep = prepare_symbol(
        DailyBars(extra_days, extra_close.copy(), extra_close + 0.2, extra_close - 0.2, extra_close.copy())
    )
    minutes = {
        ("AAA", session.day): _flat_minutes(
            session.day, float(extra_close[len(days) + index]), low=float(extra_close[len(days) + index]) - 0.1, high=float(extra_close[len(days) + index]) + 0.1
        )
        for index, session in enumerate(sessions)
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
    assert trade["reason"] == "time"
    assert trade["hold_sessions"] == 3
    assert trade["exit_day"] == sessions[2].day.isoformat()


def test_stop_gap_fills_at_the_open():
    days, prep = _pullback_series()
    sessions = []
    day = _next_weekday(days[-1])
    while len(sessions) < 2:
        if day.weekday() < 5:
            sessions.append(Session(day, 570, 600))
        day += timedelta(days=1)
    entry_px = float(prep["close"][-1])
    minutes = {
        ("AAA", sessions[0].day): _flat_minutes(sessions[0].day, entry_px, low=entry_px - 0.1, high=entry_px + 0.1),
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
    days = _days(220)
    slow_close = np.linspace(100, 70, 220)
    high = slow_close + 0.2
    low = slow_close - 0.2
    slow = prepare_symbol(DailyBars(days, slow_close, high, low, slow_close.copy()))
    entry = _next_weekday(days[-1])
    session = Session(entry, 570, 600)
    minutes = {("ZZZ", entry): _flat_minutes(entry, float(slow["close"][-1]), low=float(slow["close"][-1]) - 0.2, high=float(slow["close"][-1]) + 0.2)}
    from research.swing_d7_v1.simulate import _slow_signal, _swing_signal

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


def test_spec_hash_is_stable_and_locks_lookback():
    payload = build_spec(["AAA", "BBB"], starting_equity=100.0, cutoff="2026-12-23", universe_sha256="abc")
    assert payload["lookback_sessions"] == 7
    assert payload["parameter_search"] is False
    assert payload["uncapped_exit_scored"] is False
    assert payload["gated_model"] == "E2"
    assert spec_hash(payload) == spec_hash(dict(payload))
    changed = dict(payload)
    changed["lookback_sessions"] = 5
    assert spec_hash(changed) != spec_hash(payload)
