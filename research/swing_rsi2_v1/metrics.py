"""Gate statistics, bootstrap interval, and the capital table.

These functions only read a finished run. They do not change fills or rules.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from research.swing_rsi2_v1.spec import GATES


def trade_frame(trades: Sequence[Mapping]) -> List[Mapping]:
    return [trade for trade in trades if trade.get("strategy") == "C" or "strategy" not in trade]


def closed_stats(trades: Sequence[Mapping]) -> dict:
    rows = list(trades)
    if not rows:
        return {
            "n": 0,
            "sessions": 0,
            "mean_ret": None,
            "median_ret": None,
            "win_rate": None,
            "profit_factor": None,
            "net_pnl": 0.0,
            "mean_hold": None,
        }
    rets = np.array([row["ret"] for row in rows], dtype=np.float64)
    pnls = np.array([row["pnl"] for row in rows], dtype=np.float64)
    wins = pnls[pnls > 0].sum()
    losses = pnls[pnls < 0].sum()
    if losses < 0:
        profit_factor = float(wins / abs(losses)) if wins else 0.0
    else:
        profit_factor = None if wins > 0 else None
    return {
        "n": len(rows),
        "sessions": len({row["entry_day"] for row in rows}),
        "mean_ret": float(rets.mean()),
        "median_ret": float(np.median(rets)),
        "win_rate": float(np.mean(pnls > 0)),
        "profit_factor": None if profit_factor is None else float(profit_factor),
        "net_pnl": float(pnls.sum()),
        "mean_hold": float(np.mean([row["hold_sessions"] for row in rows])),
    }


def block_bootstrap_mean(trades: Sequence[Mapping], *, block: int, draws: int, seed: int) -> dict:
    """95% interval for the mean trade return, resampling contiguous entry sessions."""
    if not trades:
        return {"low": None, "high": None, "draws": 0}
    by_day: Dict[str, List[float]] = defaultdict(list)
    for row in trades:
        by_day[row["entry_day"]].append(float(row["ret"]))
    sessions = [by_day[day] for day in sorted(by_day)]
    if len(sessions) < block:
        return {"low": None, "high": None, "draws": 0, "reason": "fewer sessions than the block length"}
    rng = np.random.default_rng(seed)
    n_sess = len(sessions)
    means = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        chosen: List[float] = []
        filled = 0
        while filled < n_sess:
            start = int(rng.integers(0, n_sess))
            for step in range(block):
                group = sessions[(start + step) % n_sess]
                chosen.extend(group)
                filled += 1
                if filled >= n_sess:
                    break
        means[draw] = float(np.mean(chosen))
    return {
        "low": float(np.quantile(means, 0.025)),
        "high": float(np.quantile(means, 0.975)),
        "draws": draws,
    }


def by_year(trades: Sequence[Mapping]) -> Dict[str, dict]:
    groups: Dict[str, List[Mapping]] = defaultdict(list)
    for row in trades:
        groups[row["exit_day"][:4]].append(row)
    return {year: closed_stats(rows) for year, rows in sorted(groups.items())}


def breadth(trades: Sequence[Mapping], years: Sequence[str]) -> dict:
    yearly = by_year(trades)
    flags = {year: bool(yearly.get(year, {}).get("net_pnl", 0.0) > 0) for year in years}
    return {"years": flags, "positive": sum(flags.values())}


def concentration(trades: Sequence[Mapping]) -> dict:
    stats = closed_stats(trades)
    yearly = by_year(trades)
    total = stats["net_pnl"]
    shares = {}
    if total > 0:
        shares = {year: yearly[year]["net_pnl"] / total for year in yearly}
    best_year = max(yearly, key=lambda year: yearly[year]["net_pnl"]) if yearly else None
    kept = [row for row in trades if best_year is None or row["exit_day"][:4] != best_year]
    return {
        "shares": shares,
        "max_share": max(shares.values()) if shares else None,
        "best_year": best_year,
        "mean_ret_without_best_year": closed_stats(kept)["mean_ret"],
    }


def equity_path(dates: Sequence, equity: Sequence[float], start_equity: float) -> dict:
    series = np.array([start_equity, *equity], dtype=np.float64)
    peak = np.maximum.accumulate(series)
    drawdown = (peak - series) / peak
    max_i = int(np.argmax(drawdown))
    max_dd = float(drawdown[max_i]) if len(drawdown) else 0.0
    peak_at = int(np.argmax(series[: max_i + 1])) if max_i else 0
    recovery = None
    if max_dd > 0:
        peak_value = series[peak_at]
        later = np.where(series[max_i:] >= peak_value - 1e-6)[0]
        recovery = None if len(later) == 0 else int(later[0])
    diffs = np.diff(series)
    gross_profit = float(series[-1] - start_equity) if len(series) else 0.0
    return {
        "end_equity": float(series[-1]) if len(series) else start_equity,
        "net_profit": gross_profit,
        "max_drawdown": max_dd,
        "max_drawdown_dollars": float((peak - series).max()) if len(series) else 0.0,
        "recovery_sessions": recovery,
        "avg_daily_pnl": float(diffs.mean()) if len(diffs) else 0.0,
        "sessions": int(len(diffs)),
        "total_return": float(series[-1] / start_equity - 1.0) if start_equity else None,
    }


def deployed(start_equity: float, equity: Sequence[float], gross: Sequence[float], net_profit: float) -> dict:
    gross_arr = np.array(list(gross), dtype=np.float64) if len(gross) else np.array([0.0])
    eq = np.array(list(equity), dtype=np.float64) if len(equity) else np.array([np.nan])
    avg_gross = float(gross_arr.mean()) if gross_arr.size else 0.0
    utilization = float(np.nanmean(gross_arr / eq)) if eq.size else None
    return {
        "avg_gross": avg_gross,
        "avg_gross_over_equity": utilization,
        "return_on_equity": float(net_profit / start_equity) if start_equity else None,
        "return_on_deployed": float(net_profit / avg_gross) if avg_gross else None,
    }


def fill_rate(attempts: Sequence[Mapping], strategy: Optional[str] = None) -> dict:
    rows = [row for row in attempts if strategy is None or row.get("strategy") == strategy]
    filled = [row for row in rows if row["status"] == "filled"]
    unfilled = [row for row in rows if row["status"] == "unfilled"]
    return {
        "attempts": len(rows),
        "filled": len(filled),
        "unfilled": len(unfilled),
        "fill_rate": (len(filled) / len(rows)) if rows else None,
    }


def fallback_share(trades: Sequence[Mapping]) -> float:
    if not trades:
        return 0.0
    return float(np.mean([1.0 if row["fallback"] else 0.0 for row in trades]))


def evaluate_gates(swing_trades: Sequence[Mapping], book_b: dict, book_d: dict) -> dict:
    """Apply the seven locked gates. Thresholds come from the spec, not from the results."""
    stats = closed_stats(swing_trades)
    boot = block_bootstrap_mean(
        swing_trades,
        block=GATES["bootstrap_block_sessions"],
        draws=GATES["bootstrap_draws"],
        seed=GATES["bootstrap_seed"],
    )
    conc = concentration(swing_trades)
    years = breadth(swing_trades, GATES["breadth_years"])
    fell = fallback_share(swing_trades)
    gate1 = stats["n"] >= GATES["min_closed_trades"] and stats["sessions"] >= GATES["min_entry_sessions"]
    gate2 = stats["mean_ret"] is not None and stats["mean_ret"] > 0
    gate3 = boot["low"] is not None and boot["low"] > 0
    gate4 = (
        conc["max_share"] is not None
        and conc["max_share"] <= GATES["year_profit_share_max"]
        and conc["mean_ret_without_best_year"] is not None
        and conc["mean_ret_without_best_year"] > 0
    )
    gate5 = years["positive"] >= GATES["breadth_min_positive"]
    gate6 = (
        book_d["net_profit"] > book_b["net_profit"]
        and book_d["max_drawdown"] <= book_b["max_drawdown"] + GATES["drawdown_worse_allowance"]
    )
    gate7 = fell <= GATES["fallback_trade_share_max"]
    flags = {
        "1_sample": bool(gate1),
        "2_expectancy": bool(gate2),
        "3_confidence": bool(gate3),
        "4_concentration": bool(gate4),
        "5_breadth": bool(gate5),
        "6_portfolio": bool(gate6),
        "7_completeness": bool(gate7),
    }
    if not flags["2_expectancy"] or not flags["6_portfolio"]:
        verdict = "FAIL"
    elif all(flags.values()):
        verdict = "PASS"
    else:
        verdict = "INCONCLUSIVE"
    return {
        "gates": flags,
        "verdict": verdict,
        "stats": stats,
        "bootstrap": boot,
        "concentration": conc,
        "breadth": years,
        "fallback_share": fell,
    }


def capital_table(avg_daily: float, max_dd_dollars: float, start_equity: float, sizes: Iterable[float]) -> List[dict]:
    """Linear scaling. Extra capital is not a substitute for negative expectancy."""
    rows = []
    for size in sizes:
        scale = size / start_equity if start_equity else float("nan")
        rows.append(
            {
                "equity": float(size),
                "avg_daily_pnl": float(avg_daily * scale),
                "max_drawdown_dollars": float(max_dd_dollars * scale),
            }
        )
    return rows


def capital_for_daily(avg_daily: float, start_equity: float, target: float) -> Optional[float]:
    if avg_daily <= 0 or start_equity <= 0:
        return None
    return float(target * start_equity / avg_daily)


def exit_breakdown(trades: Sequence[Mapping]) -> Dict[str, int]:
    counts: Dict[str, int] = defaultdict(int)
    for row in trades:
        counts[row["reason"]] += 1
    return dict(counts)


def top_symbols(trades: Sequence[Mapping], n: int = 5) -> List[dict]:
    pnl: Dict[str, float] = defaultdict(float)
    for row in trades:
        pnl[row["symbol"]] += row["pnl"]
    ranked = sorted(pnl.items(), key=lambda item: item[1], reverse=True)
    return [{"symbol": sym, "pnl": float(value)} for sym, value in ranked[:n]]
