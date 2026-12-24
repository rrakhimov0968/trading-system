"""Score SWING_D7_V1 once. Read-only market data; no orders and no live-loop edits."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from research.swing_d7_v1.data import (
    BAR_CACHE,
    D7_CACHE,
    append_ledger,
    extend_cached_daily,
    fetch_calendar,
    fetch_minutes,
    fetch_yahoo,
    ledger_has,
    load_daily,
    load_minutes,
    quote_spot_check,
    read_account_equity,
)
from research.swing_d7_v1.reporting import write_report
from research.swing_d7_v1.simulate import (
    DailyBars,
    Session,
    _last_before,
    _slow_signal,
    _swing_signal,
    limit_from_minutes,
    prepare_symbol,
    run_portfolio,
)
from research.swing_d7_v1.spec import build_spec, spec_hash
from research.swing_rsi2_v1.audit_logs import measure_submit_delay
from research.swing_rsi2_v1.metrics import (
    block_bootstrap_mean,
    by_year,
    capital_for_daily,
    capital_table,
    closed_stats,
    concentration,
    deployed,
    equity_path,
    evaluate_gates,
    exit_breakdown,
    fallback_share,
    fill_rate,
    top_symbols,
)
from research.swing_rsi2_v1.spec import FOLDS

ET = ZoneInfo("America/New_York")
ROOT = Path("/Users/ravshan/trading-system")
REPORT = Path(
    "/Users/ravshan/Library/Application Support/Cursor/AgentStores/"
    "cursor_agent_stores/bc-85f383a4-f64e-4e4a-9d78-f7bdec09f71b/files/docs/swing-d7-v1-results.md"
)
HELD_OUT_START = date(2019, 1, 1)
FOLD_START = date(2017, 1, 1)


def _symbols() -> list:
    text = (ROOT / "data" / "sp100_constituents.txt").read_text()
    return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]


def _cutoff(calendar: list) -> date:
    now = datetime.now(ET)
    completed = []
    for row in calendar:
        day = date.fromisoformat(row["day"])
        close = datetime(day.year, day.month, day.day, row["close_minute"] // 60, row["close_minute"] % 60, tzinfo=ET)
        if close + timedelta(minutes=30) <= now:
            completed.append(day)
    if not completed:
        raise RuntimeError("No completed session is available")
    return completed[-1]


def _available_cutoff(calendar_cutoff: date) -> date:
    """Last completed session whose daily bar is actually in the cache."""
    frame = load_daily("SPY")
    if frame is None or frame.empty:
        raise RuntimeError("SPY daily bars are not available")
    last = date.fromisoformat(str(frame["day"].iloc[-1]))
    return min(calendar_cutoff, last)


def _sessions(calendar: list, cutoff: date) -> list:
    return [
        Session(date.fromisoformat(row["day"]), int(row["open_minute"]), int(row["close_minute"]))
        for row in calendar
        if date.fromisoformat(row["day"]) <= cutoff
    ]


def _daily_bars(frame: pd.DataFrame, cutoff: date) -> DailyBars:
    frame = frame[frame["day"] <= cutoff.isoformat()].drop_duplicates("day", keep="last")
    days = [date.fromisoformat(value) for value in frame["day"].tolist()]
    return DailyBars(
        days,
        frame["open"].to_numpy(dtype=float),
        frame["high"].to_numpy(dtype=float),
        frame["low"].to_numpy(dtype=float),
        frame["close"].to_numpy(dtype=float),
    )


def _audit_prices(prepared: dict, sessions: list) -> dict:
    cal = [session.day for session in sessions]
    symbols = []
    gaps = []
    for symbol, prep in prepared.items():
        if symbol == "SPY" or not prep["day"]:
            continue
        first, last = prep["day"][0], prep["day"][-1]
        expected = [day for day in cal if first <= day <= last]
        missing = [day for day in expected if day not in prep["at"]]
        close = prep["close"]
        ratios = close[1:] / close[:-1]
        for idx in np.where((ratios > 1.4) | (ratios < 1 / 1.4))[0]:
            gaps.append(
                {
                    "symbol": symbol,
                    "day": prep["day"][idx + 1].isoformat(),
                    "ratio": round(float(ratios[idx]), 3),
                }
            )
        symbols.append(
            {
                "symbol": symbol,
                "bars": len(prep["day"]),
                "first": first.isoformat(),
                "last": last.isoformat(),
                "missing": len(missing),
                "source": prep.get("source", "alpaca_sip_raw"),
            }
        )
    return {"symbols": symbols, "split_like_gaps": gaps}


def _needed(prepared: dict, sessions: list, start: date, end: date) -> dict:
    days = [session.day for session in sessions]
    needed = {symbol: set() for symbol in prepared if symbol != "SPY"}
    for index, day in enumerate(days):
        if day < start or day > end:
            continue
        for symbol, prep in prepared.items():
            if symbol == "SPY":
                continue
            if _swing_signal(prep, day):
                for step in range(3):
                    if index + step < len(days):
                        needed[symbol].add(days[index + step])
            if not _slow_signal(prep, day):
                continue
            bar_i = _last_before(prep["day"], day)
            if bar_i < 0:
                continue
            stop = round(float(prep["close"][bar_i]) * 0.98, 2)
            entry_open = None
            for step in range(60):
                if index + step >= len(days):
                    break
                sess = days[index + step]
                needed[symbol].add(sess)
                row = prep["at"].get(sess)
                if row is None:
                    continue
                if step == 0:
                    entry_open = float(prep["open"][row])
                    if entry_open <= stop:
                        break
                    continue
                if prep["open"][row] <= stop or prep["low"][row] <= stop:
                    break
                prev = _last_before(prep["day"], sess)
                if prev >= 0 and prep["day"][prev] >= day and np.isfinite(prep["rsi14"][prev]) and prep["rsi14"][prev] > 70:
                    break
                if (
                    entry_open is not None
                    and prev >= 0
                    and prep["day"][prev] > day
                    and prep["low"][prev] < entry_open * 0.96
                ):
                    break
    return needed


def _load_minutes(needed: dict) -> dict:
    loaded = {}
    for symbol, days in needed.items():
        for day in days:
            bars = load_minutes(symbol, day)
            if bars is not None and len(bars):
                loaded[(symbol, day)] = bars
    return loaded


def _pack(result, strategy: str | None = None) -> dict:
    trades = [row for row in result.trades if strategy is None or row["strategy"] == strategy]
    path = equity_path(result.dates, result.equity, result.start_equity)
    path["deployed"] = deployed(result.start_equity, result.equity, result.gross, path["net_profit"])
    path["trades"] = closed_stats(trades)
    path["exits"] = exit_breakdown(trades)
    path["fallback_share"] = fallback_share(trades)
    path["fills"] = fill_rate(result.attempts, strategy)
    path["yearly"] = by_year(trades)
    path["skips"] = result.skips
    path["open_positions"] = len(result.open_positions)
    return path


def _corr(left, right) -> dict:
    if len(left.dates) != len(right.dates):
        return {"all": None, "worst5": None}
    base_l = np.array([left.start_equity, *left.equity])
    base_r = np.array([right.start_equity, *right.equity])
    ret_l = np.diff(base_l) / base_l[:-1]
    ret_r = np.diff(base_r) / base_r[:-1]
    if len(ret_l) < 5 or np.std(ret_l) == 0 or np.std(ret_r) == 0:
        return {"all": None, "worst5": None}
    worst = ret_l <= np.quantile(ret_l, 0.05)

    def coef(a, b):
        if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    return {"all": coef(ret_l, ret_r), "worst5": coef(ret_l[worst], ret_r[worst])}


def _verdict(flags: dict) -> str:
    if not flags["2_expectancy"] or not flags["6_portfolio"]:
        return "FAIL"
    if all(flags.values()):
        return "PASS"
    return "INCONCLUSIVE"


def main() -> None:
    lock_only = "--lock-only" in sys.argv
    symbols = _symbols()
    universe_sha = hashlib.sha256("\n".join(symbols).encode()).hexdigest()
    delay = measure_submit_delay(ROOT / "logs")
    if delay.get("median") is None:
        raise RuntimeError("Could not measure the live submit delay")
    delay_seconds = int(round(delay["median"]))
    account = read_account_equity()
    pinned = _pinned_spec(universe_sha)
    if pinned is not None:
        account["equity"] = pinned["starting_equity"]
        delay_seconds = int(pinned["submit_delay_seconds"])
        if pinned.get("delay"):
            delay = pinned["delay"]
        cutoff_pin = pinned["cutoff"]
    else:
        cutoff_pin = None
    calendar = fetch_calendar(cache=BAR_CACHE)
    calendar_cutoff = date.fromisoformat(cutoff_pin) if cutoff_pin else _cutoff(calendar)
    names = symbols + ["SPY"]
    status = extend_cached_daily(names, calendar_cutoff)
    yahoo = []
    for symbol, state in status.items():
        frame = load_daily(symbol)
        empty = frame is None or frame.empty or state == "missing"
        if empty and symbol != "SPY":
            print(f"Alpaca has no series for {symbol}; trying Yahoo", flush=True)
            if fetch_yahoo(symbol):
                yahoo.append(symbol)
    cutoff = date.fromisoformat(cutoff_pin) if cutoff_pin else _available_cutoff(calendar_cutoff)
    payload = build_spec(
        symbols,
        starting_equity=account["equity"],
        cutoff=cutoff.isoformat(),
        universe_sha256=universe_sha,
        submit_delay_seconds=delay_seconds,
    )
    digest = spec_hash(payload)
    if ledger_has("heldout_finished", digest):
        raise RuntimeError("The held-out window was already scored for this specification")
    D7_CACHE.mkdir(parents=True, exist_ok=True)
    (D7_CACHE / "spec.json").write_text(json.dumps(payload, indent=2))
    if not ledger_has("spec_tagged", digest):
        append_ledger(
            "spec_tagged",
            {
                "spec_hash": digest,
                "cutoff": cutoff.isoformat(),
                "calendar_cutoff": calendar_cutoff.isoformat(),
                "starting_equity": account["equity"],
                "submit_delay_seconds": delay_seconds,
                "universe_sha256": universe_sha,
                "delay": delay,
            },
        )
    print(
        f"Tagged {digest} cutoff={cutoff.isoformat()} equity={account['equity']:.2f} delay={delay_seconds}s",
        flush=True,
    )
    if lock_only:
        print("LOCK_ONLY held-out window not scored", flush=True)
        return

    prepared = {}
    sources = {}
    for symbol in names:
        frame = load_daily(symbol)
        if frame is None or frame.empty:
            sources[symbol] = "missing"
            continue
        prepared[symbol] = prepare_symbol(_daily_bars(frame, cutoff))
        prepared[symbol]["source"] = "yahoo" if symbol in yahoo or "source" in frame.columns else "alpaca_sip_raw"
        sources[symbol] = prepared[symbol]["source"]
    sessions = _sessions(calendar, cutoff)
    audit = _audit_prices(prepared, sessions)
    audit["yahoo"] = yahoo
    audit["missing"] = [symbol for symbol, source in sources.items() if source == "missing"]
    audit["account"] = account
    audit["delay"] = delay
    (D7_CACHE / "manifest.json").write_text(
        json.dumps(
            {
                "feed": "sip",
                "adjustment": "raw",
                "cutoff": cutoff.isoformat(),
                "symbols": len(symbols),
                "bar_cache": str(BAR_CACHE),
                "yahoo": yahoo,
                "missing": audit["missing"],
                "daily_status": status,
            },
            indent=2,
            default=str,
        )
    )
    print(
        f"Daily ready. Missing={audit['missing']} yahoo={yahoo} split-like gaps={len(audit['split_like_gaps'])}",
        flush=True,
    )

    needed = _needed(prepared, sessions, FOLD_START, cutoff)
    total_days = sum(len(days) for days in needed.values())
    print(f"Minute days to cache: {total_days}", flush=True)
    cal_map = {row["day"]: row for row in calendar}
    requests = 0
    for index, symbol in enumerate(symbols, start=1):
        requests += fetch_minutes(symbol, sorted(needed.get(symbol, ())), cal_map, cache=BAR_CACHE)
        if index % 10 == 0:
            print(f"Minute fetch {index}/{len(symbols)} requests={requests}", flush=True)
    print(f"Minute requests {requests}. Loading cache.", flush=True)
    minutes = _load_minutes(needed)
    print(f"Loaded {len(minutes)} minute sessions", flush=True)

    fold_rows = []
    for name, start_s, end_s in FOLDS:
        fold = run_portfolio(
            portfolio="C",
            cost_bps=5,
            delay_seconds=delay_seconds,
            start=date.fromisoformat(start_s),
            end=date.fromisoformat(end_s),
            equity0=account["equity"],
            n_symbols=len(symbols),
            order=symbols,
            prepared=prepared,
            calendar=sessions,
            minutes=minutes,
        )
        stats = closed_stats(fold.trades)
        path = equity_path(fold.dates, fold.equity, fold.start_equity)
        fold_rows.append({"name": name, "trades": stats, "net_profit": path["net_profit"], "max_drawdown": path["max_drawdown"]})
        print(f"Fold {name}: trades={stats['n']} mean_ret={stats['mean_ret']} pnl={path['net_profit']:.0f}", flush=True)
    append_ledger("folds_recorded", {"spec_hash": digest, "folds": fold_rows})

    append_ledger("heldout_started", {"spec_hash": digest})
    runs = {}
    for bps in (5, 10):
        for portfolio in ("A", "B", "C", "D"):
            print(f"Held-out {portfolio} {bps} bps", flush=True)
            runs[(portfolio, bps)] = run_portfolio(
                portfolio=portfolio,
                cost_bps=bps,
                delay_seconds=delay_seconds,
                start=HELD_OUT_START,
                end=cutoff,
                equity0=account["equity"],
                n_symbols=len(symbols),
                order=symbols,
                prepared=prepared,
                calendar=sessions,
                minutes=minutes,
            )
        for model in ("E1", "E0"):
            print(f"Diagnostic {model} C {bps} bps", flush=True)
            runs[(model, bps)] = run_portfolio(
                portfolio="C",
                cost_bps=bps,
                delay_seconds=delay_seconds,
                start=HELD_OUT_START,
                end=cutoff,
                equity0=account["equity"],
                n_symbols=len(symbols),
                order=symbols,
                prepared=prepared,
                calendar=sessions,
                minutes=minutes,
                entry_model=model,
            )

    swing5 = [row for row in runs[("C", 5)].trades if row["strategy"] == "C"]
    swing10 = [row for row in runs[("C", 10)].trades if row["strategy"] == "C"]
    path_b = equity_path(runs[("B", 5)].dates, runs[("B", 5)].equity, account["equity"])
    path_d = equity_path(runs[("D", 5)].dates, runs[("D", 5)].equity, account["equity"])
    decision = evaluate_gates(swing5, path_b, path_d)
    stats10 = closed_stats(swing10)
    decision["gates"]["2_expectancy"] = bool(
        decision["gates"]["2_expectancy"] and stats10["mean_ret"] is not None and stats10["mean_ret"] > 0
    )
    path_b10 = equity_path(runs[("B", 10)].dates, runs[("B", 10)].equity, account["equity"])
    path_d10 = equity_path(runs[("D", 10)].dates, runs[("D", 10)].equity, account["equity"])
    decision["verdict"] = _verdict(decision["gates"])
    decision["gate6_10bps"] = bool(
        path_d10["net_profit"] > path_b10["net_profit"]
        and path_d10["max_drawdown"] <= path_b10["max_drawdown"] + 0.02
    )
    decision["mean_ret_10bps"] = stats10["mean_ret"]

    context = {
        "spec_hash": digest,
        "payload": payload,
        "account": account,
        "delay": delay,
        "audit": {key: audit[key] for key in ("yahoo", "missing", "split_like_gaps")},
        "coverage": _coverage_summary(audit),
        "folds": fold_rows,
        "decision": decision,
        "books": {f"{portfolio}_{bps}": _pack(runs[(portfolio, bps)]) for portfolio in ("A", "B", "C", "D") for bps in (5, 10)},
        "diagnostics": {f"{model}_{bps}": _pack(runs[(model, bps)], "C") for model in ("E0", "E1") for bps in (5, 10)},
        "correlation": {
            "bc_5": _corr(runs[("B", 5)], runs[("C", 5)]),
            "bd_5": _corr(runs[("B", 5)], runs[("D", 5)]),
        },
        "cosignals": _cosignals(prepared, sessions, symbols),
        "capital": _capital(runs[("C", 5)], runs[("C", 10)], runs[("D", 5)], account["equity"]),
        "leaders": {
            "top": top_symbols(swing5),
            "expensive": _expensive(prepared, symbols),
        },
        "breadth_2026": by_year(swing5).get("2026"),
        "concentration_detail": concentration(swing5),
        "bootstrap_10": block_bootstrap_mean(swing10, block=5, draws=2000, seed=20261215),
        "history_counts": [list(row) for row in _history_counts()],
        "bias": _next_day_bias(runs[("C", 5)].attempts, prepared, sessions),
        "mae": _mae(swing5),
        "gap_through": sum(1 for row in swing5 if row["gap_through"]),
        "early_closes": sum(1 for session in sessions if session.close_minute < 16 * 60),
        "heldout_sessions": sum(1 for session in sessions if HELD_OUT_START <= session.day <= cutoff),
    }
    context["books"]["D_5_all"] = _pack(runs[("D", 5)], None)
    context["books"]["B_5_all"] = _pack(runs[("B", 5)], None)
    context["books"]["D_10_all"] = _pack(runs[("D", 10)], None)
    context["quote_check"] = _quote_check(runs[("C", 5)].attempts, sessions, delay_seconds)
    (D7_CACHE / "heldout_summary.json").write_text(json.dumps(context, default=str))
    write_report(REPORT, context)
    append_ledger("heldout_finished", {"spec_hash": digest, "verdict": decision["verdict"], "gates": decision["gates"]})
    print(f"VERDICT {decision['verdict']}", flush=True)
    print(f"REPORT {REPORT}", flush=True)


def _coverage_summary(audit: dict) -> dict:
    rows = audit["symbols"]
    return {
        "names": len(rows),
        "median_bars": float(np.median([row["bars"] for row in rows])) if rows else 0,
        "names_with_holes": sum(1 for row in rows if row["missing"]),
        "hole_bars": int(sum(row["missing"] for row in rows)),
        "short_history": [row for row in rows if row["bars"] < 200],
    }


def _cosignals(prepared, sessions, symbols) -> dict:
    swing = slow = both = 0
    for session in sessions:
        if session.day < HELD_OUT_START:
            continue
        for symbol in symbols:
            prep = prepared.get(symbol)
            is_swing = _swing_signal(prep, session.day)
            is_slow = _slow_signal(prep, session.day)
            swing += int(is_swing)
            slow += int(is_slow)
            both += int(is_swing and is_slow)
    return {"swing": swing, "slow": slow, "both": both}


def _capital(book_c5, book_c10, book_d5, equity: float) -> dict:
    def row(result):
        path = equity_path(result.dates, result.equity, equity)
        return path["avg_daily_pnl"], path["max_drawdown_dollars"], path

    c5_avg, c5_dd, c5 = row(book_c5)
    c10_avg, c10_dd, c10 = row(book_c10)
    d5_avg, d5_dd, d5 = row(book_d5)
    sizes = [50_000, equity, 150_000, 250_000, 500_000, 1_000_000]
    return {
        "c5": capital_table(c5_avg, c5_dd, equity, sizes),
        "c10": capital_table(c10_avg, c10_dd, equity, sizes),
        "d5": capital_table(d5_avg, d5_dd, equity, sizes),
        "targets": {
            target: {
                "c5": capital_for_daily(c5_avg, equity, target),
                "c10": capital_for_daily(c10_avg, equity, target),
                "d5": capital_for_daily(d5_avg, equity, target),
            }
            for target in (300, 400, 500)
        },
        "c5_path": c5,
        "c10_path": c10,
        "d5_path": d5,
    }


def _expensive(prepared, symbols) -> list:
    rows = []
    for symbol in symbols:
        prep = prepared.get(symbol)
        if not prep:
            continue
        held = [prep["close"][i] for i, day in enumerate(prep["day"]) if day >= HELD_OUT_START]
        if not held:
            continue
        median = float(np.median(held))
        if median >= 1000:
            rows.append({"symbol": symbol, "median_close": round(median, 2)})
    return rows


def _quote_check(attempts, sessions, delay_seconds: int) -> dict:
    from datetime import datetime, timedelta, timezone

    by_day = {session.day: session for session in sessions}
    filled = [row for row in attempts if row["status"] == "filled" and row["strategy"] == "C"]
    rng = np.random.default_rng(20261215)
    if len(filled) > 200:
        chosen = rng.choice(len(filled), size=200, replace=False)
        filled = [filled[int(i)] for i in chosen]
    samples = []
    for row in filled:
        day = date.fromisoformat(row["day"])
        session = by_day.get(day)
        bars = load_minutes(row["symbol"], day)
        if session is None or bars is None or len(bars) == 0:
            continue
        limit = limit_from_minutes(bars, session, delay_seconds)
        if limit is None:
            continue
        submit = datetime(day.year, day.month, day.day, tzinfo=ET) + timedelta(minutes=session.open_minute, seconds=delay_seconds)
        samples.append({"symbol": row["symbol"], "submit": submit.astimezone(timezone.utc), "limit": limit})
    try:
        return quote_spot_check(samples)
    except Exception:
        return {"compared": 0, "note": "historical quote check failed"}


def _pinned_spec(universe_sha: str):
    """Reuse the first tagged spec. A later delay or equity read cannot retag."""
    path = D7_CACHE / "ledger.jsonl"
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("event") == "spec_tagged" and row.get("universe_sha256") == universe_sha:
            return row
    return None


def _next_day_bias(attempts, prepared, sessions) -> dict:
    order = [session.day for session in sessions]
    loc = {day: index for index, day in enumerate(order)}

    def mean_for(status):
        values = []
        for attempt in attempts:
            if attempt["strategy"] != "C" or attempt["status"] != status:
                continue
            prep = prepared.get(attempt["symbol"])
            day = date.fromisoformat(attempt["day"])
            index = loc.get(day)
            if prep is None or index is None or index + 1 >= len(order):
                continue
            today = prep["at"].get(day)
            nxt = prep["at"].get(order[index + 1])
            if today is None or nxt is None or prep["close"][today] <= 0:
                continue
            values.append(float(prep["close"][nxt] / prep["close"][today] - 1.0))
        if not values:
            return None, 0
        return float(np.mean(values)), len(values)

    filled, n_filled = mean_for("filled")
    missed, n_missed = mean_for("unfilled")
    return {"filled_next_close": filled, "filled_n": n_filled, "unfilled_next_close": missed, "unfilled_n": n_missed}


def _mae(trades) -> dict:
    if not trades:
        return {"median_adverse": None, "median_favorable": None}
    return {
        "median_adverse": float(np.median([-row["mae"] for row in trades])),
        "median_favorable": float(np.median([row["mfe"] for row in trades])),
    }


def _history_counts() -> list:
    import sqlite3

    connection = sqlite3.connect(f"file:{ROOT / 'trading_system.db'}?mode=ro", uri=True, timeout=30)
    try:
        return connection.execute(
            "SELECT strategy_name, COUNT(*), SUM(CASE WHEN executed THEN 1 ELSE 0 END) FROM trade_history GROUP BY strategy_name"
        ).fetchall()
    finally:
        connection.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        text = str(exc)
        if "ALPACA" in text or len(text) > 500:
            text = text[:400]
        print(f"STOPPED {text}", file=sys.stderr)
        raise SystemExit(1) from None
