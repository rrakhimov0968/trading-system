"""Streamlit monitoring dashboard reading real persisted state from SQLite and state/."""
from datetime import datetime
from pathlib import Path
import json
import os
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from config.settings import DatabaseConfig, LLMConfig
from utils.database import EquityCurve, IterationLog, TradeHistory, AuditReportLog
from utils.local_llm import OllamaClient

st.set_page_config(
    page_title="Trading System Monitor",
    layout="wide",
)


def _read_json(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


st.title("Trading System Monitor")
st.caption("Reads persisted state from SQLite and `state/` — never spawns a duplicate orchestrator.")

try:
    url = make_url(os.getenv("MONITOR_DATABASE_URL") or DatabaseConfig.from_env().url)
    if url.get_backend_name() == "sqlite":
        url = url.set(database=Path(url.database).resolve().as_uri()).update_query_dict({"mode": "ro", "uri": "true"})
    engine = create_engine(url)
except Exception:
    st.error("Could not load monitoring database configuration.")
    st.stop()

risk_state = _read_json(os.getenv("RISK_STATE_PATH", "state/risk_session.json"))
tracker_state = _read_json(os.getenv("ORDER_TRACKER_STATE_PATH", "state/order_tracker.json"))
schedule_state = _read_json(os.getenv("SIGNAL_SCHEDULE_STATE_PATH", "state/signal_schedule.json"))
emergency_active = Path("EMERGENCY_STOP").exists()

with st.sidebar:
    st.header("Controls & Status")
    if st.button("Refresh"):
        st.rerun()

    st.write("**Configured mode:**", os.getenv("TRADING_MODE", "paper"))

    st.write("**Signal timeframe:**", os.getenv("SIGNAL_TIMEFRAME", "1Day"))

    st.write(f"**Last Signal Date (ET):** `{schedule_state.get('last_signal_date_et', 'none')}`")

    if emergency_active:
        st.error("EMERGENCY_STOP is active. New entries are blocked.")
    else:
        st.success("EMERGENCY_STOP not set")

    st.markdown("---")
    st.header("Local Ollama")
    ollama_config = LLMConfig.ollama_from_env()
    if ollama_config:
        ollama = OllamaClient(
            base_url=ollama_config.base_url or "http://localhost:11434",
            model=ollama_config.model or "qwen2.5:14b",
        )
        if ollama.is_available():
            models = ollama.list_models()
            st.success(f"Online ({ollama.model})")
            if models:
                st.caption("Installed: " + ", ".join(models[:6]))
        else:
            st.warning("Ollama daemon not reachable (system runs in deterministic mode)")
    else:
        st.info("Ollama disabled (`ENABLE_OLLAMA=false`)")

with Session(engine) as session:
    trades = session.query(TradeHistory).order_by(TradeHistory.timestamp.desc()).limit(100).all()
    equities = list(reversed(session.query(EquityCurve).order_by(EquityCurve.timestamp.desc()).limit(500).all()))
    iterations = session.query(IterationLog).order_by(IterationLog.timestamp.desc()).limit(50).all()
    reports = session.query(AuditReportLog).order_by(AuditReportLog.timestamp.desc()).limit(10).all()

    trade_rows = [
        {
            "timestamp": t.timestamp,
            "symbol": t.symbol,
            "action": t.action.value if t.action else "",
            "strategy": t.strategy_name,
            "qty": t.qty,
            "price": t.price,
            "fill_price": t.fill_price,
            "executed": t.executed,
            "order_id": t.order_id,
            "error": t.error or "",
        }
        for t in trades
    ]
    equity_rows = [
        {
            "timestamp": e.timestamp,
            "equity": e.equity,
            "cash": e.cash,
            "buying_power": e.buying_power,
            "total_return_pct": e.total_return,
            "daily_return_pct": e.daily_return,
        }
        for e in equities
    ]
    iteration_rows = [
        {
            "iteration": it.iteration_number,
            "timestamp": it.timestamp,
            "generated": it.signals_generated,
            "approved": it.signals_approved,
            "executed": it.signals_executed,
            "duration_s": round(it.duration_seconds or 0.0, 2),
        }
        for it in iterations
    ]
    report_rows = [
        {"timestamp": r.timestamp, "type": r.report_type, "summary": r.summary}
        for r in reports
    ]

col1, col2, col3, col4 = st.columns(4)
latest_equity = equity_rows[-1]["equity"] if equity_rows else None
col1.metric("Latest Equity", f"${latest_equity:,.2f}" if latest_equity is not None else "N/A")
col2.metric(
    "Session Start Equity",
    f"${float(risk_state['start_equity']):,.2f}" if risk_state.get("start_equity") else "N/A",
)
daily_orders = sum((tracker_state.get("daily_order_count") or {}).values())
col3.metric("Orders Today (ET)", str(daily_orders))
col4.metric("Logged Trades", str(len(trade_rows)))

if equity_rows:
    st.subheader("Equity Curve")
    eq_df = pd.DataFrame(equity_rows)
    fig = px.line(eq_df, x="timestamp", y="equity", title="Account Equity")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Recent Trades")
if trade_rows:
    st.dataframe(pd.DataFrame(trade_rows), use_container_width=True)
else:
    st.info("No trades logged yet.")

st.subheader("Recent Iterations")
if iteration_rows:
    st.dataframe(pd.DataFrame(iteration_rows), use_container_width=True)

if report_rows:
    st.subheader("Latest Audit Reports")
    for rep in report_rows[:3]:
        with st.expander(f"{rep['type']} — {rep['timestamp']}"):
            st.write(rep["summary"])

st.caption(f"Last rendered: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
