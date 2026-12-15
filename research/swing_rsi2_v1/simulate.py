"""Deterministic daily-signal, minute-execution simulator.

No network, no credentials, and no orders. The caller supplies prices.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from research.swing_rsi2_v1.indicators import simple_rsi, sma, wilder_atr, wilder_rsi

BPS = 10_000.0


@dataclass
class Session:
    day: date
    open_minute: int
    close_minute: int


@dataclass
class MinuteBars:
    minute: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray

    def __len__(self) -> int:
        return int(len(self.minute))


@dataclass
class DailyBars:
    day: Sequence[date]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray


@dataclass
class _Pos:
    symbol: str
    strategy: str
    qty: int
    entry_raw: float
    stop: float
    entry_idx: int
    entry_day: date
    signal_day: date
    signal_close: float
    fallback: bool
    entry_kind: str
    pending_exit: Optional[str] = None
    mae: float = 0.0
    mfe: float = 0.0


@dataclass
class _Order:
    symbol: str
    strategy: str
    qty: int
    limit_price: float
    signal_day: date
    signal_close: float
    atr: float
    reserved: float
    fill_now: Optional[float] = None


@dataclass
class RunResult:
    portfolio: str
    cost_bps: float
    entry_model: str
    start_equity: float
    dates: List[date] = field(default_factory=list)
    equity: List[float] = field(default_factory=list)
    gross: List[float] = field(default_factory=list)
    swing_gross: List[float] = field(default_factory=list)
    trades: List[dict] = field(default_factory=list)
    attempts: List[dict] = field(default_factory=list)
    skips: Dict[str, int] = field(default_factory=dict)
    open_positions: List[dict] = field(default_factory=list)
    final_cash: float = 0.0


def eligible_offset(delay_seconds: int) -> Optional[int]:
    """Minutes after the open of the first bar that starts at or after the delay."""
    if delay_seconds <= 0:
        return None
    whole, rem = divmod(int(delay_seconds), 60)
    return whole if rem == 0 else whole + 1


def reference_offset(delay_seconds: int) -> Optional[int]:
    """Minutes after the open of the last minute bar that ended at or before submission."""
    if delay_seconds <= 0:
        return None
    whole, _rem = divmod(int(delay_seconds), 60)
    return whole - 1


def round_cents(price: float) -> float:
    return round(float(price) + 1e-9, 2)


def swing_stop(fill: float, atr: float) -> float:
    """Tighter of 5% below the raw fill and 2x Wilder ATR, in cents, fixed from the fill."""
    distance = 0.05 * fill
    if np.isfinite(atr) and atr > 0:
        distance = min(distance, 2.0 * float(atr))
    return round_cents(fill - distance)


def size_order(
    equity: float,
    price: float,
    n_symbols: int,
    cash: float,
    limit_price: float,
    stop_distance: float,
    cost_bps: float,
) -> Tuple[int, Optional[str]]:
    """Whole shares from equity / symbol count, with the 20% cap and the 2% risk check."""
    if equity <= 0 or price <= 0 or n_symbols <= 0 or limit_price <= 0:
        return 0, "one_share"
    budget = min(equity / n_symbols, 0.20 * equity, cash)
    qty = int(budget / price)
    if qty < 1:
        return 0, "one_share"
    unit = limit_price * (1.0 + cost_bps / BPS)
    if qty * unit > cash + 1e-6:
        qty = int(cash / unit)
    if qty < 1:
        return 0, "cash"
    if qty * max(stop_distance, 0.0) > 0.02 * equity + 1e-6:
        return 0, "risk"
    return qty, None


def prepare_symbol(bars: DailyBars) -> dict:
    """Indicators on the symbol's own completed bars, in that bar order."""
    close = np.asarray(bars.close, dtype=np.float64)
    high = np.asarray(bars.high, dtype=np.float64)
    low = np.asarray(bars.low, dtype=np.float64)
    days = list(bars.day)
    return {
        "day": days,
        "at": {day: i for i, day in enumerate(days)},
        "open": np.asarray(bars.open, dtype=np.float64),
        "high": high,
        "low": low,
        "close": close,
        "sma200": sma(close, 200),
        "sma5": sma(close, 5),
        "rsi2": wilder_rsi(close, 2),
        "atr": wilder_atr(high, low, close, 14),
        "rsi14": simple_rsi(close, 14),
    }


def _last_before(days: Sequence[date], day: date) -> int:
    lo, hi = 0, len(days)
    while lo < hi:
        mid = (lo + hi) // 2
        if days[mid] < day:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


def _on_or_before(days: Sequence[date], day: date) -> int:
    lo, hi = 0, len(days)
    while lo < hi:
        mid = (lo + hi) // 2
        if days[mid] <= day:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


def _dense(bars: Optional[MinuteBars], session: Session) -> bool:
    expected = session.close_minute - session.open_minute
    if bars is None or expected <= 0 or len(bars) < int(0.9 * expected):
        return False
    if len(bars) >= 2 and np.any(np.diff(bars.minute.astype(np.int32)) > 2):
        return False
    return True


def limit_from_minutes(bars: MinuteBars, session: Session, delay_seconds: int) -> Optional[float]:
    """Rounded close of the last minute bar that ended at or before submission."""
    ref = reference_offset(delay_seconds)
    if ref is None or len(bars) == 0:
        return None
    target = session.open_minute + ref
    pos = int(np.searchsorted(bars.minute, target, side="right")) - 1
    if pos < 0:
        return None
    return round_cents(float(bars.close[pos]))


def resolve_entry_fill(
    bars: Optional[MinuteBars],
    session: Session,
    limit_price: float,
    delay_seconds: int,
    daily_open: float,
    daily_low: float,
) -> Tuple[Optional[float], str, bool, int]:
    """Return raw fill, kind, fallback flag, and the minute-bar index (or -1)."""
    if delay_seconds <= 0:
        if bars is not None and len(bars):
            return float(bars.open[0]), "open", False, 0
        if np.isfinite(daily_open) and daily_open > 0:
            return float(daily_open), "fallback_open", True, -1
        return None, "unfilled", True, -1
    if not _dense(bars, session):
        if np.isfinite(daily_open) and daily_open <= limit_price:
            return float(daily_open), "fallback_open", True, -1
        if np.isfinite(daily_low) and daily_low < limit_price:
            return float(limit_price), "fallback_limit", True, -1
        return None, "unfilled", True, -1
    assert bars is not None
    offset = eligible_offset(delay_seconds)
    assert offset is not None
    pos = int(np.searchsorted(bars.minute, session.open_minute + offset, side="left"))
    if pos >= len(bars):
        return None, "unfilled", False, -1
    if float(bars.open[pos]) <= limit_price:
        return float(bars.open[pos]), "open", False, pos
    for j in range(pos + 1, len(bars)):
        if float(bars.low[j]) < limit_price:
            return float(limit_price), "limit", False, j
    return None, "unfilled", False, -1


def _skip(result: RunResult, reason: str) -> None:
    result.skips[reason] = result.skips.get(reason, 0) + 1


def _swing_signal(prep: Optional[dict], day: date) -> bool:
    if not prep:
        return False
    bar_i = _last_before(prep["day"], day)
    if bar_i < 0:
        return False
    close, trend, rsi = prep["close"][bar_i], prep["sma200"][bar_i], prep["rsi2"][bar_i]
    return bool(np.isfinite(close) and np.isfinite(trend) and np.isfinite(rsi) and close > trend and rsi < 5.0)


def _slow_signal(prep: Optional[dict], day: date) -> bool:
    if not prep:
        return False
    bar_i = _last_before(prep["day"], day)
    if bar_i < 29:
        return False
    rsi = prep["rsi14"][bar_i]
    return bool(np.isfinite(rsi) and rsi < 30.0)


def _scheduled_exit(pos: _Pos, prep: dict, today_idx: int, today: date) -> Optional[str]:
    bar_i = _last_before(prep["day"], today)
    if pos.strategy == "C" and bar_i >= 0 and prep["day"][bar_i] >= pos.entry_day:
        if np.isfinite(prep["sma5"][bar_i]) and prep["close"][bar_i] > prep["sma5"][bar_i]:
            return "sma5"
    if pos.strategy == "B" and bar_i >= 0 and prep["day"][bar_i] >= pos.entry_day:
        if np.isfinite(prep["rsi14"][bar_i]) and prep["rsi14"][bar_i] > 70.0:
            return "rsi70"
        if prep["day"][bar_i] > pos.entry_day and prep["low"][bar_i] < pos.entry_raw * 0.96:
            return "failure"
    if pos.strategy == "C" and today_idx - pos.entry_idx + 1 >= 3:
        return "time"
    return None


def _mark_price(prep: dict, day: date, fallback: float) -> float:
    bar_i = _on_or_before(prep["day"], day)
    if bar_i < 0:
        return fallback
    return float(prep["close"][bar_i])


def _prior_close(prep: dict, day: date, fallback: float) -> float:
    bar_i = _last_before(prep["day"], day)
    if bar_i < 0:
        return fallback
    return float(prep["close"][bar_i])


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
            reserved = qty * reserve_px * (1.0 + cost_bps / BPS)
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


def _ohlc(prep: dict, day: date) -> Optional[Tuple[float, float, float, float]]:
    i = prep["at"].get(day)
    if i is None:
        return None
    return float(prep["open"][i]), float(prep["high"][i]), float(prep["low"][i]), float(prep["close"][i])


def _resolve_day(
    result: RunResult,
    cash: float,
    sym: str,
    session: Session,
    today_idx: int,
    positions: Dict[str, _Pos],
    order: Optional[_Order],
    prep: dict,
    bars: Optional[MinuteBars],
    delay_seconds: int,
    bps: float,
) -> float:
    pos = positions.get(sym)
    plan = pos.pending_exit if pos else None
    daily = _ohlc(prep, session.day)
    daily_open = daily[0] if daily else float("nan")
    daily_low = daily[2] if daily else float("nan")
    if order is not None and pos is None and order.fill_now is not None:
        raw = float(order.fill_now)
        cash += order.reserved - order.qty * raw * (1.0 + bps / BPS)
        pos = _make_pos(order, session, today_idx, raw, "close", False)
        positions[sym] = pos
        _attempt(result, order, session, "filled", raw, False)
        # The fill is the completed close. That session's range is already over.
        return cash
    if not _dense(bars, session):
        return _fallback_day(result, cash, session, today_idx, positions, order, pos, plan, daily, delay_seconds, bps)
    assert bars is not None
    fill_j = -1
    if order is not None and pos is None:
        raw, kind, fell, fill_j = resolve_entry_fill(bars, session, order.limit_price, delay_seconds, daily_open, daily_low)
        if raw is None:
            cash += order.reserved
            _attempt(result, order, session, "unfilled", None, fell)
            return cash
        cash += order.reserved - order.qty * raw * (1.0 + bps / BPS)
        pos = _make_pos(order, session, today_idx, raw, kind, fell)
        positions[sym] = pos
        _attempt(result, order, session, "filled", raw, fell)
        plan = None

    if pos is None:
        return cash
    start_j = 0 if pos.entry_day < session.day else max(fill_j, 0)
    exit_j = _exit_index(bars, session, plan, delay_seconds)
    for j in range(start_j, len(bars)):
        raw_exit, reason = _bar_exit(pos, bars, j, exit_j, plan)
        if raw_exit is None:
            pos.mae = min(pos.mae, (float(bars.low[j]) - pos.entry_raw) / pos.entry_raw)
            pos.mfe = max(pos.mfe, (float(bars.high[j]) - pos.entry_raw) / pos.entry_raw)
            continue
        pos.mae = min(pos.mae, (raw_exit - pos.entry_raw) / pos.entry_raw)
        pos.mfe = max(pos.mfe, (raw_exit - pos.entry_raw) / pos.entry_raw)
        cash += pos.qty * raw_exit * (1.0 - bps / BPS)
        _record_trade(result, pos, session, today_idx, raw_exit, reason, pos.fallback, bps)
        positions.pop(sym, None)
        return cash
    return cash


def _exit_index(bars: MinuteBars, session: Session, plan: Optional[str], delay_seconds: int) -> Optional[int]:
    if plan is None:
        return None
    if plan == "time":
        minute = session.close_minute - 15
    else:
        offset = eligible_offset(delay_seconds)
        minute = session.open_minute if offset is None else session.open_minute + offset
    idx = int(np.searchsorted(bars.minute, minute, side="left"))
    return idx if idx < len(bars) else None


def _bar_exit(pos: _Pos, bars: MinuteBars, j: int, exit_j: Optional[int], plan: Optional[str]):
    op = float(bars.open[j])
    if op <= pos.stop:
        return op, "stop_gap"
    if plan is not None and exit_j is not None and j >= exit_j:
        return op, plan
    if float(bars.low[j]) <= pos.stop:
        return pos.stop, "stop"
    return None, None


def _make_pos(order: _Order, session: Session, today_idx: int, raw: float, kind: str, fallback: bool) -> _Pos:
    if order.strategy == "B":
        stop = round_cents(order.signal_close * 0.98)
    else:
        stop = swing_stop(raw, order.atr)
    return _Pos(
        symbol=order.symbol,
        strategy=order.strategy,
        qty=order.qty,
        entry_raw=float(raw),
        stop=float(stop),
        entry_idx=today_idx,
        entry_day=session.day,
        signal_day=order.signal_day,
        signal_close=order.signal_close,
        fallback=fallback,
        entry_kind=kind,
    )


def _fallback_day(result, cash, session, today_idx, positions, order, pos, plan, daily, delay_seconds, bps) -> float:
    op = daily[0] if daily else float("nan")
    hi = daily[1] if daily else float("nan")
    lo = daily[2] if daily else float("nan")
    cl = daily[3] if daily else float("nan")
    if order is not None and pos is None:
        raw, kind, fell, _j = resolve_entry_fill(None, session, order.limit_price, delay_seconds, op, lo)
        if raw is None:
            cash += order.reserved
            _attempt(result, order, session, "unfilled", None, True)
            return cash
        cash += order.reserved - order.qty * raw * (1.0 + bps / BPS)
        pos = _make_pos(order, session, today_idx, raw, kind, True)
        positions[order.symbol] = pos
        _attempt(result, order, session, "filled", raw, True)
        plan = None
    if pos is None:
        return cash
    pos.fallback = True
    if np.isfinite(op) and op <= pos.stop:
        return _fallback_close(result, cash, positions, pos, session, today_idx, op, "stop_gap", bps)
    if plan not in (None, "time") and np.isfinite(op):
        return _fallback_close(result, cash, positions, pos, session, today_idx, op, plan, bps)
    if np.isfinite(lo) and lo <= pos.stop:
        return _fallback_close(result, cash, positions, pos, session, today_idx, pos.stop, "stop", bps)
    if plan == "time" and np.isfinite(cl):
        return _fallback_close(result, cash, positions, pos, session, today_idx, cl, "time", bps)
    if np.isfinite(lo):
        pos.mae = min(pos.mae, (lo - pos.entry_raw) / pos.entry_raw)
    if np.isfinite(hi):
        pos.mfe = max(pos.mfe, (hi - pos.entry_raw) / pos.entry_raw)
    return cash


def _fallback_close(result, cash, positions, pos, session, today_idx, raw, reason, bps) -> float:
    cash += pos.qty * raw * (1.0 - bps / BPS)
    pos.mae = min(pos.mae, (raw - pos.entry_raw) / pos.entry_raw)
    _record_trade(result, pos, session, today_idx, raw, reason, True, bps)
    positions.pop(pos.symbol, None)
    return cash


def _record_trade(result, pos: _Pos, session: Session, today_idx: int, raw: float, reason: str, fallback: bool, bps: float) -> None:
    entry_eff = pos.entry_raw * (1.0 + bps / BPS)
    exit_eff = raw * (1.0 - bps / BPS)
    result.trades.append(
        {
            "symbol": pos.symbol,
            "strategy": pos.strategy,
            "qty": pos.qty,
            "entry_day": pos.entry_day.isoformat(),
            "exit_day": session.day.isoformat(),
            "entry_raw": pos.entry_raw,
            "exit_raw": float(raw),
            "pnl": float((exit_eff - entry_eff) * pos.qty),
            "ret": float(exit_eff / entry_eff - 1.0) if entry_eff else 0.0,
            "reason": reason,
            "hold_sessions": today_idx - pos.entry_idx + 1,
            "fallback": bool(pos.fallback or fallback),
            "entry_kind": pos.entry_kind,
            "stop": pos.stop,
            "mae": float(pos.mae),
            "mfe": float(pos.mfe),
            "signal_day": pos.signal_day.isoformat(),
            "signal_close": pos.signal_close,
            "gap_through": bool(reason == "stop_gap" and raw < pos.stop - 0.01),
        }
    )


def _attempt(result, order: _Order, session: Session, status: str, raw: Optional[float], fallback: bool) -> None:
    result.attempts.append(
        {
            "day": session.day.isoformat(),
            "symbol": order.symbol,
            "strategy": order.strategy,
            "status": status,
            "raw": None if raw is None else float(raw),
            "fallback": bool(fallback),
            "signal_day": order.signal_day.isoformat(),
            "signal_close": order.signal_close,
        }
    )


def _run_spy(result: RunResult, prep: Optional[dict], cal: Sequence[Session], start: date, end: date, bps: float) -> RunResult:
    if not prep:
        return result
    cash = result.start_equity
    qty = 0
    entry_raw = 0.0
    entry_day = None
    for session in cal:
        if session.day < start or session.day > end:
            continue
        row = _ohlc(prep, session.day)
        if row is None:
            if qty:
                result.dates.append(session.day)
                result.equity.append(cash + qty * entry_raw)
                result.gross.append(qty * entry_raw)
                result.swing_gross.append(0.0)
            continue
        if qty == 0 and row[0] > 0:
            qty = int(cash / row[0])
            if qty >= 1:
                entry_raw = row[0]
                entry_day = session.day
                cash -= qty * row[0] * (1.0 + bps / BPS)
        gross = qty * row[3]
        result.dates.append(session.day)
        result.equity.append(cash + gross)
        result.gross.append(gross)
        result.swing_gross.append(0.0)
    result.final_cash = cash
    if qty and entry_day is not None:
        result.open_positions.append(
            {"symbol": "SPY", "strategy": "A", "qty": qty, "entry_raw": entry_raw, "stop": None, "entry_day": entry_day.isoformat()}
        )
    return result
