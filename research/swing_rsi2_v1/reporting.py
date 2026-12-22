"""User-facing SWING_RSI2_V1 report. Numbers come from the scored run."""
from __future__ import annotations

from pathlib import Path


def _pct(value, digits=2) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.{digits}f}%"


def _bps(value) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 10_000:.1f} bps"


def _money(value, digits=0) -> str:
    if value is None:
        return "n/a"
    number = float(value)
    sign = "-" if number < 0 else ""
    return f"{sign}${abs(number):,.{digits}f}"


def _num(value, digits=1) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):,.{digits}f}"


def _yn(flag: bool) -> str:
    return "Pass" if flag else "Fail"


def write_report(path: Path, context: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_render(context))


def _render(ctx: dict) -> str:
    decision = ctx["decision"]
    account = ctx["account"]
    delay = ctx["delay"]
    c5 = ctx["books"]["C_5"]
    c10 = ctx["books"]["C_10"]
    b5 = ctx["books"]["B_5"]
    d5 = ctx["books"]["D_5"]
    b10 = ctx["books"]["B_10"]
    d10 = ctx["books"]["D_10"]
    a5 = ctx["books"]["A_5"]
    gates = decision["gates"]
    stats = decision["stats"]
    speed = gates["2_expectancy"] and (stats.get("mean_hold") or 99) <= 3
    diversify = gates["6_portfolio"]
    lines = [
        "---",
        "cursor:",
        '  subagentId: "bc-fced8d84-3933-5766-bcba-44bf493941d4"',
        "---",
        "",
        "# SWING_RSI2_V1 results",
        "",
        f"**Verdict: {decision['verdict']}.**",
        "",
        "The held-out window was scored once under the locked rules. No threshold was moved after the results, and no order was sent.",
        "",
        f"Speed objective: **{'Met' if speed else 'Not met'}.** Diversification objective: **{'Met' if diversify else 'Not met'}.**",
        "",
        "## What was scored",
        "",
        f"Specification hash `{ctx['spec_hash']}`. Standalone swing book and the combined book were scored on Portfolio C and Portfolio D under the E2 minute-bar replay, with the locked stop and the 3-session cap, from 2019-01-01 through {ctx['payload']['cutoff']}.",
        "",
        f"Starting equity is the paper account equity read at {account['as_of_et']} ET: **{_money(account['equity'], 2)}**. Cash was {_money(account['cash'], 2)}. The universe is the current S&P 100 file, **{ctx['payload']['loaded_symbol_count']}** tickers. 2026 is partial through the cutoff and is not one of the seven breadth years.",
        "",
        "## Seven gates",
        "",
        "Gates 1 through 5 and gate 7 use standalone Portfolio C. Gate 2 has to clear both 5 bps and 10 bps per side. Gate 6 compares Portfolio D with Portfolio B at 5 bps. The 10 bps portfolio comparison is shown beside it and is not an extra gate.",
        "",
        "| Gate | Requirement | Result | |",
        "| --- | --- | --- | --- |",
        f"| 1 Sample | At least 300 closed trades and 100 entry sessions | {stats['n']} trades, {stats['sessions']} sessions | {_yn(gates['1_sample'])} |",
        f"| 2 Expectancy | Mean net return per trade positive at 5 bps and at 10 bps | 5 bps {_bps(stats['mean_ret'])}; 10 bps {_bps(decision.get('mean_ret_10bps'))} | {_yn(gates['2_expectancy'])} |",
        f"| 3 Confidence | Lower 95% block-bootstrap bound on the 5 bps mean above zero | {_bps(decision['bootstrap'].get('low'))} to {_bps(decision['bootstrap'].get('high'))} | {_yn(gates['3_confidence'])} |",
        f"| 4 Concentration | No year over half of net profit, and mean return stays positive without the best year | max share {_pct(decision['concentration'].get('max_share'))}; without {decision['concentration'].get('best_year')} {_bps(decision['concentration'].get('mean_ret_without_best_year'))} | {_yn(gates['4_concentration'])} |",
        f"| 5 Breadth | Positive net P&L in at least 5 of 2019–2025 | {decision['breadth']['positive']} of 7 | {_yn(gates['5_breadth'])} |",
        f"| 6 Portfolio | D mark-to-market profit above B, and D max drawdown no more than 2 points worse | D {_money(d5['net_profit'])} vs B {_money(b5['net_profit'])}; drawdowns {_pct(d5['max_drawdown'])} vs {_pct(b5['max_drawdown'])} | {_yn(gates['6_portfolio'])} |",
        f"| 7 Completeness | Trades using a daily fallback at or below 5% | {_pct(decision['fallback_share'])} | {_yn(gates['7_completeness'])} |",
        "",
        f"At 10 bps, D profit is {_money(d10['net_profit'])} against B {_money(b10['net_profit'])}, and the drawdowns are {_pct(d10['max_drawdown'])} and {_pct(b10['max_drawdown'])}. That stress comparison {'clears' if decision.get('gate6_10bps') else 'misses'} the same profit and drawdown test.",
        "",
        "A fail on gate 2 or gate 6 is a fail. The other gates, when gate 2 and gate 6 pass, make the result inconclusive rather than a pass.",
        "",
        "## Speed",
        "",
        "The question is whether capital can be turned over inside one to three sessions at a fill the live loop can actually reach.",
        "",
        f"Closed swing trades at 5 bps: win rate {_pct(stats.get('win_rate'))}, profit factor {_num(stats.get('profit_factor'), 2)}, average hold {_num(stats.get('mean_hold'), 2)} sessions, net P&L {_money(stats.get('net_pnl'))}. Exit counts: {_counts(c5['exits'])}. Fill rate {_pct(c5['fills'].get('fill_rate'))} on {c5['fills'].get('attempts')} entry attempts ({c5['fills'].get('unfilled')} unfilled).",
        "",
        f"The next session's close-to-close move averaged {_pct(ctx['bias'].get('filled_next_close'))} after filled entries (n={ctx['bias'].get('filled_n')}) and {_pct(ctx['bias'].get('unfilled_next_close'))} after unfilled entries (n={ctx['bias'].get('unfilled_n')}).",
        "",
        f"Median adverse excursion was {_pct(ctx['mae'].get('median_adverse'))} and median favorable excursion was {_pct(ctx['mae'].get('median_favorable'))}. {ctx['gap_through']} stop exits gapped through the stop by more than one cent.",
        "",
        "E2 submits on the first minute bar at or after the observed median delay. The limit is the rounded close of the last minute bar that had already finished, and a later bar fills only when its low is strictly below that limit. Slippage is applied after that price. Partial fills are not modeled.",
        "",
        "## Diversification",
        "",
        "The question is whether the swing book improves the account the slow book already runs, or whether it buys the same names on the same bad days.",
        "",
        f"Over the held-out window the slow book made {_money(b5['net_profit'])} with a max drawdown of {_pct(b5['max_drawdown'])}. The combined book made {_money(d5['net_profit'])} with a max drawdown of {_pct(d5['max_drawdown'])}. The difference in profit is {_money(d5['net_profit'] - b5['net_profit'])}. The drawdown difference is {_pct(d5['max_drawdown'] - b5['max_drawdown'])}.",
        "",
        f"Daily-return correlation of B and C was {_num(ctx['correlation']['bc_5'].get('all'), 2)}. On B's worst 5% of days it was {_num(ctx['correlation']['bc_5'].get('worst5'), 2)}. Correlation of B and D was {_num(ctx['correlation']['bd_5'].get('all'), 2)} overall and {_num(ctx['correlation']['bd_5'].get('worst5'), 2)} on those same days.",
        "",
        f"Signal counts in the held-out window: slow {ctx['cosignals']['slow']}, swing {ctx['cosignals']['swing']}, both on the same symbol and session {ctx['cosignals']['both']}. Combined-book skips: {_counts(d5['skips'])}.",
        "",
        f"Average gross exposure in the combined book was {_money(d5['deployed']['avg_gross'])} ({_pct(d5['deployed'].get('avg_gross_over_equity'))} of equity). Swing-only average gross was {_money(c5['deployed']['avg_gross'])}.",
        "",
        "## Edge, by year",
        "",
        _year_table(c5["yearly"]),
        "",
        f"Leave-one-year-out drops {decision['concentration'].get('best_year')}. 2026 partial-year closed-trade P&L is {_money((ctx.get('breadth_2026') or {}).get('net_pnl'))} on {(ctx.get('breadth_2026') or {}).get('n', 0)} trades.",
        "",
        f"Largest swing contributors at 5 bps: {_leaders(ctx['leaders']['top'])}.",
        "",
        "## Capital and the $300–500 a day check",
        "",
        f"Portfolio C at 5 bps returned {_pct(c5.get('total_return'))} on equity ({_pct(c5['deployed'].get('return_on_equity'))} on starting equity, {_pct(c5['deployed'].get('return_on_deployed'))} on average deployed capital). Average daily mark-to-market P&L, flat sessions included, was {_money(c5.get('avg_daily_pnl'), 2)}. Max dollar drawdown was {_money(c5.get('max_drawdown_dollars'))}. Recovery from that drawdown took {c5.get('recovery_sessions') if c5.get('recovery_sessions') is not None else 'the rest of the window, unrecovered'} sessions.",
        "",
        "The table scales those averages linearly. It does not resize whole shares, and extra capital does not turn a non-positive daily average into $300 a day.",
        "",
        "| Equity | C 5 bps avg day | C 5 bps max drawdown | C 10 bps avg day | D 5 bps avg day | D 5 bps max drawdown |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for left, mid, right in zip(ctx["capital"]["c5"], ctx["capital"]["c10"], ctx["capital"]["d5"]):
        label = _money(left["equity"])
        if abs(left["equity"] - account["equity"]) < 1:
            label = f"{label} (current)"
        lines.append(
            f"| {label} | {_money(left['avg_daily_pnl'], 2)} | {_money(left['max_drawdown_dollars'])} | {_money(mid['avg_daily_pnl'], 2)} | {_money(right['avg_daily_pnl'], 2)} | {_money(right['max_drawdown_dollars'])} |"
        )
    lines.extend(["", "| Target | Capital at C 5 bps | Capital at C 10 bps | Capital at D 5 bps |", "| --- | ---: | ---: | ---: |"])
    for target, values in ctx["capital"]["targets"].items():
        lines.append(
            f"| {_money(int(target))} / day | {_capital_need(values['c5'])} | {_capital_need(values['c10'])} | {_capital_need(values['d5'])} |"
        )
    lines.extend(
        [
            "",
            f"SPY buy-and-hold over the same window, one entry at the first open plus 5 bps, ended at {_money(a5['end_equity'])} ({_pct(a5.get('total_return'))}, max drawdown {_pct(a5['max_drawdown'])}).",
            "",
            "## Reference fills",
            "",
            "E0 buys the signal close. E1 buys the next session's first regular print. Neither is gated. If E1 were profitable and E2 were not, the edge would sit on an open the live loop does not reach, and the verdict would stay a fail.",
            "",
            f"| Model | 5 bps mean return | 5 bps trades | 10 bps mean return | 10 bps net P&L |",
            f"| --- | ---: | ---: | ---: | ---: |",
            f"| E0 | {_bps(ctx['diagnostics']['E0_5']['trades'].get('mean_ret'))} | {ctx['diagnostics']['E0_5']['trades']['n']} | {_bps(ctx['diagnostics']['E0_10']['trades'].get('mean_ret'))} | {_money(ctx['diagnostics']['E0_10']['net_profit'])} |",
            f"| E1 | {_bps(ctx['diagnostics']['E1_5']['trades'].get('mean_ret'))} | {ctx['diagnostics']['E1_5']['trades']['n']} | {_bps(ctx['diagnostics']['E1_10']['trades'].get('mean_ret'))} | {_money(ctx['diagnostics']['E1_10']['net_profit'])} |",
            f"| E2 | {_bps(stats.get('mean_ret'))} | {stats['n']} | {_bps(decision.get('mean_ret_10bps'))} | {_money(c10['net_profit'])} |",
            "",
            "## 2017–2018 folds",
            "",
            "Four chronological folds, locked rules, 5 bps, Portfolio C only. This is a weak check. It was not used to change anything.",
            "",
            "| Fold | Trades | Mean return | Net profit | Max drawdown |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for fold in ctx["folds"]:
        lines.append(
            f"| {fold['name']} | {fold['trades']['n']} | {_bps(fold['trades'].get('mean_ret'))} | {_money(fold['net_profit'])} | {_pct(fold['max_drawdown'])} |"
        )
    spot = ctx.get("quote_check") or {}
    lines.extend(
        [
            "",
            "## Read-only audit",
            "",
            f"1. **Daily buy cap.** `OrderTracker` sums every symbol and blocks the next buy at `MAX_ORDERS_PER_DAY`, default 10. The cap is per account, not per strategy. The current loop increments it only after a buy fill. The research spec skips the 11th signal whether or not the earlier order fills, and in the combined book the slow book takes the slots first.",
            f"2. **Live stop.** The live path cannot attach the locked swing stop. `strategy_agent` sets every buy's stop at 2% under the last completed close, and the risk agent keeps that price. `submit_guarded_entry` rests it as a day-limit OTO stop for whole shares. The watchdog then recomputes a simple-average ATR stop and ratchets the resting stop toward the tighter of that, a 5% hard stop, and the stored 2% price. It is not 2× Wilder ATR, it is not fixed at the fill, and there is no 3-session liquidation. The scored book still uses the locked stop.",
            f"3. **Limit.** A buy limit is the latest ask, rounded to cents, and the order is refused when the quote is missing or older than 60 seconds. E2 uses the last completed minute close as that price. The quote check compared {spot.get('compared', 0)} submit-time asks with that proxy"
            + (
                f" (mean ask minus proxy {_num(spot.get('mean_ask_minus_proxy_bps'), 1)} bps). It did not change any fill."
                if spot.get("compared")
                else ". Historical quotes did not change any fill."
            ),
            f"4. **Submit delay.** On {delay.get('n')} sessions whose first iteration started within 15 minutes of the open, the median time from 09:30 ET to the execution handler was {delay.get('median')} seconds (p25 {delay.get('p25')}, p75 {delay.get('p75')}, min {delay.get('min')}, max {delay.get('max')}). E2 uses {ctx['payload']['submit_delay_seconds']} seconds.",
            "5. **Exits.** Ordinary sells are market orders, day time-in-force, after the resting stop is cancelled. The scored morning exit uses the same delay as the entry. The forced exit is the bar 15 minutes before the session close, including early closes.",
            "6. **Feed and adjustment.** The live bar request sets neither feed nor adjustment. A probe of SPY on 2024-01-02 matched SIP raw (close 472.65) and differed from IEX (close 472.66). The cache uses SIP and raw. Minute bars are filtered to the regular session.",
            "7. **Time exit.** The watchdog interval is 60 seconds, confirmed in the December 15, 2026 startup log. That cycle is fast enough to host a 15-minute-before-close check later. Nothing in the loop does it now.",
            "8. **Strategy tag.** `trade_history.strategy_name` is required. Rows on the read: "
            + ", ".join(f"{row[0]} {row[1]} ({row[2]} executed)" for row in ctx["history_counts"])
            + ". Nothing writes `SWING_RSI2_V1`. Position-manager exits are stored as `PositionManager`.",
            f"9. **Account.** Equity {_money(account['equity'], 2)}, cash {_money(account['cash'], 2)}, buying power {_money(account['buying_power'], 2)}, {ctx['payload']['loaded_symbol_count']} constituents, read {account['as_of_et']} ET. Sizing uses this equity and divides by {ctx['payload']['loaded_symbol_count']}. The $10,000 fallback was not used. The research book does not borrow; the paper account's buying-power multiplier is 4 and was not used.",
            "",
            "## Data",
            "",
            f"Held-out sessions: {ctx['heldout_sessions']}. Early closes in the cached calendar through the cutoff: {ctx['early_closes']}. Names with a bar series: {ctx['coverage']['names']}. Median daily bars: {_num(ctx['coverage']['median_bars'], 0)}. Names with at least one missing session inside their own span: {ctx['coverage']['names_with_holes']} ({ctx['coverage']['hole_bars']} missing bars, left unpatched). Split-like daily gaps, close ratio beyond 1.4: {len(ctx['audit']['split_like_gaps'])}. Prices stayed raw."
            + (
                " " + ", ".join(f"{gap['symbol']} {gap['day']} ×{gap['ratio']}" for gap in ctx["audit"]["split_like_gaps"]) + "."
                if ctx["audit"]["split_like_gaps"]
                else ""
            ),
            "",
            f"Alpaca had no series for: {', '.join(ctx['audit']['missing']) or 'none'}. Yahoo was used only for: {', '.join(ctx['audit']['yahoo']) or 'none'}.",
            "",
            "Short histories (under 200 daily bars): "
            + (", ".join(f"{row['symbol']} {row['bars']} from {row['first']}" for row in ctx["coverage"]["short_history"]) or "none")
            + ".",
            "",
            "The universe is today's S&P 100 membership, not the membership at each past date, so names that left the index are absent. "
            + (
                "Median held-out closes at or above $1,000: " + ", ".join(f"{row['symbol']} {_money(row['median_close'], 0)}" for row in ctx["leaders"]["expensive"]) + "."
                if ctx["leaders"]["expensive"]
                else "No held-out median close was at or above $1,000."
            ),
            "",
            "Bars are cached outside the git checkout at `~/.cache/swing-rsi2-v1`, with `manifest.json` recording SIP, raw, the cutoff, and any Yahoo symbols.",
            "",
            "## What this does not change",
            "",
            "The paper process was left running. No live strategy, flag, or risk cap was edited. The no-stop, 2% stop, uncapped-hold, and random tie-break diagnostics were not run; the approved pass was one E2 evaluation plus the E0 and E1 references. A paper trial was not opened.",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def _counts(mapping: dict) -> str:
    if not mapping:
        return "none"
    return ", ".join(f"{key} {value}" for key, value in sorted(mapping.items()))


def _year_table(yearly: dict) -> str:
    lines = ["| Year | Trades | Net P&L | Mean return |", "| --- | ---: | ---: | ---: |"]
    for year, stats in yearly.items():
        lines.append(f"| {year} | {stats['n']} | {_money(stats['net_pnl'])} | {_bps(stats.get('mean_ret'))} |")
    if len(lines) == 2:
        lines.append("| — | 0 | $0 | n/a |")
    return "\n".join(lines)


def _leaders(rows: list) -> str:
    if not rows:
        return "none"
    return ", ".join(f"{row['symbol']} {_money(row['pnl'])}" for row in rows)


def _capital_need(value) -> str:
    if value is None:
        return "not reachable"
    return _money(value)
