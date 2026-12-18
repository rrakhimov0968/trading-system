"""IBS daily signal on the RSI2 minute-execution engine.

Fill, stop, sizing, and slow-book rules are imported from the locked RSI2
simulator. This module only replaces the swing entry and the one-session exit.
"""
from __future__ import annotations

from datetime import date
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from research.swing_ibs_v1.spec import IBS_BUY_MAX, WARMUP_CLOSES
from research.swing_rsi2_v1.simulate import (
    DailyBars,
    MinuteBars,
    RunResult,
    Session,
    _Order,
    _Pos,
    _dense,
    _last_before,
    _mark_price,
    _ohlc,
    _prior_close,
    _resolve_day,
    _run_spy,
    _skip,
    _slow_signal,
    limit_from_minutes,
    prepare_symbol as prepare_rsi2_symbol,
    round_cents,
    size_order,
)


def ibs_value(high: float, low: float, close: float) -> Optional[float]:
    """Internal bar strength. A bar with high equal to low has no IBS."""
    if not (np.isfinite(high) and np.isfinite(low) and np.isfinite(close)):
        return None
    if high == low:
        return None
    return float((close - low) / (high - low))


def ibs_buy(high: float, low: float, close: float) -> bool:
    """Buy when IBS is 0.2 or lower. Compared without a rounded quotient."""
    if ibs_value(high, low, close) is None:
        return False
    # 1e-12 absorbs binary rounding on an exact 0.2 print. It is not a looser IBS level.
    return bool((close - low) <= IBS_BUY_MAX * (high - low) + 1e-12)


def prepare_symbol(bars: DailyBars) -> dict:
    prep = prepare_rsi2_symbol(bars)
    high = prep["high"]
    low = prep["low"]
    close = prep["close"]
    span = high - low
    ibs = np.full(close.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(high) & np.isfinite(low) & np.isfinite(close) & (span != 0)
    ibs[valid] = (close[valid] - low[valid]) / span[valid]
    prep["ibs"] = ibs
    return prep


def _swing_signal(prep: Optional[dict], day: date) -> bool:
    if not prep:
        return False
    bar_i = _last_before(prep["day"], day)
    if bar_i < WARMUP_CLOSES - 1:
        return False
    return ibs_buy(float(prep["high"][bar_i]), float(prep["low"][bar_i]), float(prep["close"][bar_i]))


def _scheduled_exit(pos: _Pos, prep: dict, today_idx: int, today: date) -> Optional[str]:
    bar_i = _last_before(prep["day"], today)
    if pos.strategy == "B" and bar_i >= 0 and prep["day"][bar_i] >= pos.entry_day:
        if np.isfinite(prep["rsi14"][bar_i]) and prep["rsi14"][bar_i] > 70.0:
            return "rsi70"
        if prep["day"][bar_i] > pos.entry_day and prep["low"][bar_i] < pos.entry_raw * 0.96:
            return "failure"
    if pos.strategy == "C" and today_idx > pos.entry_idx:
        return "session"
    return None


def run_portfolio(
    *,
    portfolio: str,
    cost_bps: float,
    delay_seconds: int,
    start: date,
    end: date,
    equity0: float,
    n_symbols: int,
    order: Sequence[str],
    prepared: Mapping[str, dict],
    calendar: Sequence[Session],
    minutes: Mapping[Tuple[str, date], MinuteBars],
    entry_model: str = "E2",
) -> RunResult:
    """Run portfolio A, B, C, or D from ``start`` through ``end`` inclusive."""
    if portfolio not in {"A", "B", "C", "D"}:
        raise ValueError(portfolio)
    result = RunResult(portfolio, float(cost_bps), entry_model, float(equity0), final_cash=float(equity0))
    cal = [session for session in calendar if session.day <= end]
    if portfolio == "A":
        return _run_spy(result, prepared.get("SPY"), cal, start, end, float(cost_bps))

    exec_delay = 0 if entry_model == "E1" else int(delay_seconds)
    use_b = portfolio in {"B", "D"}
    use_c = portfolio in {"C", "D"}
    cash = float(equity0)
    positions: Dict[str, _Pos] = {}

    for today_idx, session in enumerate(cal):
        if session.day < start or session.day > end:
            continue
        for pos in positions.values():
            pos.pending_exit = _scheduled_exit(pos, prepared[pos.symbol], today_idx, session.day)

        candidates: List[Tuple[str, str]] = []
        if use_b:
            candidates.extend((sym, "B") for sym in order if _slow_signal(prepared.get(sym), session.day))
        if use_c:
            candidates.extend((sym, "C") for sym in order if _swing_signal(prepared.get(sym), session.day))

        orders: Dict[str, _Order] = {}
        buys = 0
        open_equity = cash
        for pos in positions.values():
            open_equity += pos.qty * _prior_close(prepared[pos.symbol], session.day, pos.entry_raw)
        available = cash
        for sym, strategy in candidates:
            if sym in positions:
                _skip(result, "b_owns" if strategy == "C" and positions[sym].strategy == "B" else "held")
                continue
            if sym in orders:
                _skip(result, "b_owns")
                continue
            if buys >= 10:
                _skip(result, "cap")
                continue
            prep = prepared.get(sym)
            if prep is None:
                _skip(result, "no_bar")
                continue
            bar_i = _last_before(prep["day"], session.day)
            if bar_i < 0:
                _skip(result, "no_bar")
                continue
            signal_close = float(prep["close"][bar_i])
            atr = float(prep["atr"][bar_i]) if np.isfinite(prep["atr"][bar_i]) else float("nan")
            bars = minutes.get((sym, session.day))
            dense = _dense(bars, session)
            daily = _ohlc(prep, session.day)
            if exec_delay <= 0:
                if dense and bars is not None and len(bars):
                    limit_price = float(bars.open[0])
                else:
                    limit_price = daily[0] if daily else None
            elif dense and bars is not None:
                limit_price = limit_from_minutes(bars, session, exec_delay)
            else:
                limit_price = round_cents(daily[0]) if daily else None
            if limit_price is None or limit_price <= 0:
                _skip(result, "no_bar")
                continue
            if strategy == "B":
                stop_anchor = round_cents(signal_close * 0.98)
                stop_distance = max(signal_close - stop_anchor, 0.0)
                if limit_price <= stop_anchor:
                    _skip(result, "stop_above_limit")
                    continue
            else:
                stop_distance = 0.05 * signal_close
                if np.isfinite(atr) and atr > 0:
                    stop_distance = min(stop_distance, 2.0 * atr)
            fill_now = signal_close if entry_model == "E0" else None
            qty, why = size_order(
                open_equity,
                signal_close,
                n_symbols,
                available,
                float(fill_now or limit_price),
                stop_distance,
                cost_bps,
            )
            if why:
                _skip(result, why)
                continue
            reserve_px = float(fill_now or limit_price)
            reserved = qty * reserve_px * (1.0 + cost_bps / 10_000.0)
            available -= reserved
            orders[sym] = _Order(
                sym, strategy, qty, float(limit_price), prep["day"][bar_i], signal_close, atr, reserved, fill_now
            )
            buys += 1
        cash = available

        for sym in list(dict.fromkeys([*positions.keys(), *orders.keys()])):
            cash = _resolve_day(
                result,
                cash,
                sym,
                session,
                today_idx,
                positions,
                orders.get(sym),
                prepared[sym],
                minutes.get((sym, session.day)),
                exec_delay,
                float(cost_bps),
            )
        gross = 0.0
        swing = 0.0
        for pos in positions.values():
            price = _mark_price(prepared[pos.symbol], session.day, pos.entry_raw)
            value = pos.qty * price
            gross += value
            if pos.strategy == "C":
                swing += value
        result.dates.append(session.day)
        result.equity.append(cash + gross)
        result.gross.append(gross)
        result.swing_gross.append(swing)

    result.final_cash = cash
    for pos in positions.values():
        result.open_positions.append(
            {
                "symbol": pos.symbol,
                "strategy": pos.strategy,
                "qty": pos.qty,
                "entry_raw": pos.entry_raw,
                "stop": pos.stop,
                "entry_day": pos.entry_day.isoformat(),
            }
        )
    return result
