"""
Local Champion-Challenger ML Trainer & Ollama Post-Mortem for Apple Silicon (M4 Pro).

Runs offline (nightly or weekly):
1. Loads historical OHLCV bars and realized paper/live trades from SQLite.
2. Builds lagged market-regime & technical features (strictly causal, no lookahead).
3. Trains a regularized meta-labeling classifier via purged walk-forward CV
   (LightGBM / scikit-learn if installed, otherwise pure-NumPy L2 logistic regression)
   to predict P(forward return > 0 after costs) when base strategies emit a signal.
4. Evaluates Challenger vs Baseline out-of-sample (Sharpe, max drawdown, hit rate).
5. Uses local Ollama (qwen2.5:14b) — or deterministic markdown if Ollama is offline —
   to write an actionable post-mortem to reports/challenger_report.md.
6. NEVER auto-mutates live trading configuration; writes candidate parameters to
   state/challenger_candidate.json for explicit human review.
"""
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import argparse
import json
import logging
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import get_config
from core.strategies.indicators import calculate_atr, calculate_rsi
from utils.database import DatabaseManager, TradeHistory
from utils.local_llm import OllamaClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_causal_features(df: pd.DataFrame, horizon: int = 5, cost_bps: float = 15.0) -> pd.DataFrame:
    """
    Construct strictly causal features from OHLCV data and a forward binary meta-label.

    Every feature at row t uses ONLY data available at or before bar t.
    Target y at row t is whether close[t + horizon] beats close[t] after round-trip costs.
    """
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    vol = df["volume"].astype(float) if "volume" in df.columns else pd.Series(1.0, index=df.index)

    ret_1 = close.pct_change(1)
    ret_5 = close.pct_change(5)
    ret_20 = close.pct_change(20)
    vol_20 = ret_1.rolling(20).std()
    sma_50 = close.rolling(50).mean()
    sma_200 = close.rolling(200).mean()
    rsi_14 = calculate_rsi(close, period=14)
    atr_14 = calculate_atr(high, low, close, period=14)

    feat = pd.DataFrame(
        {
            "ret_1": ret_1,
            "ret_5": ret_5,
            "ret_20": ret_20,
            "vol_20": vol_20,
            "dist_sma50": (close - sma_50) / sma_50.replace(0, np.nan),
            "trend_50_200": (sma_50 - sma_200) / sma_200.replace(0, np.nan),
            "rsi_norm": (rsi_14 - 50.0) / 50.0,
            "atr_pct": atr_14 / close.replace(0, np.nan),
            "vol_ratio": vol / vol.rolling(20).mean().replace(0, np.nan),
        },
        index=df.index,
    )

    fwd_ret = close.shift(-horizon) / close - 1.0
    cost = cost_bps / 10_000.0
    feat["fwd_net_ret"] = fwd_ret - cost
    feat["label"] = (feat["fwd_net_ret"] > 0.0).astype(int)
    return feat.replace([np.inf, -np.inf], np.nan).dropna()


def _fit_predict_logistic_numpy(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    l2: float = 1.0,
    steps: int = 300,
    lr: float = 0.1,
) -> np.ndarray:
    """Zero-dependency L2-regularized logistic regression fallback."""
    mean = X_train.mean(axis=0)
    std = np.where(X_train.std(axis=0) > 1e-8, X_train.std(axis=0), 1.0)
    Xtr = (X_train - mean) / std
    Xte = (X_test - mean) / std

    w = np.zeros(Xtr.shape[1], dtype=float)
    b = 0.0
    n = float(len(y_train))

    for _ in range(steps):
        z = np.clip(Xtr @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - y_train
        grad_w = (Xtr.T @ err) / n + (l2 / n) * w
        grad_b = float(err.mean())
        w -= lr * grad_w
        b -= lr * grad_b

    probs = 1.0 / (1.0 + np.exp(-np.clip(Xte @ w + b, -30.0, 30.0)))
    return probs


def _fit_predict_meta_model(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, str]:
    """Use LightGBM -> scikit-learn -> pure-NumPy L2 logistic regression."""
    try:
        import lightgbm as lgb  # type: ignore

        model = lgb.LGBMClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        )
        model.fit(X_train, y_train)
        return model.predict_proba(X_test)[:, 1], "lightgbm"
    except Exception:
        pass

    try:
        from sklearn.linear_model import LogisticRegression  # type: ignore
        from sklearn.pipeline import make_pipeline  # type: ignore
        from sklearn.preprocessing import StandardScaler  # type: ignore

        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500))
        pipe.fit(X_train, y_train)
        return pipe.predict_proba(X_test)[:, 1], "sklearn_logistic"
    except Exception:
        pass

    return _fit_predict_logistic_numpy(X_train, y_train, X_test), "numpy_l2_logistic"


def purged_walk_forward_eval(
    dataset: pd.DataFrame,
    n_splits: int = 4,
    purge_bars: int = 5,
    prob_threshold: float = 0.55,
) -> Dict[str, Any]:
    """
    Expanding-window purged walk-forward evaluation.

    Leaves a gap of `purge_bars` between train and test so overlapping forward
    labels never leak across the split boundary.
    """
    feature_cols = [c for c in dataset.columns if c not in ("fwd_net_ret", "label")]
    n = len(dataset)
    if n < 120:
        return {"error": f"Need >= 120 rows for purged walk-forward, got {n}"}

    fold_size = n // (n_splits + 1)
    oos_baseline_rets: List[float] = []
    oos_challenger_rets: List[float] = []
    model_used = "unknown"

    for split in range(1, n_splits + 1):
        train_end = split * fold_size - purge_bars
        test_start = split * fold_size
        test_end = min((split + 1) * fold_size, n)
        if train_end < 60 or test_end - test_start < 10:
            continue

        train_df = dataset.iloc[:train_end]
        test_df = dataset.iloc[test_start:test_end]
        if train_df["label"].nunique() < 2:
            continue

        probs, model_used = _fit_predict_meta_model(
            train_df[feature_cols].values,
            train_df["label"].values,
            test_df[feature_cols].values,
        )

        # Evaluate every non-overlapping horizon step to avoid overlapping-return inflation
        step = max(1, purge_bars)
        sampled_rets = test_df["fwd_net_ret"].values[::step]
        sampled_probs = probs[::step]

        for r, p in zip(sampled_rets, sampled_probs):
            oos_baseline_rets.append(float(r))
            oos_challenger_rets.append(float(r) if p >= prob_threshold else 0.0)

    def _stats(rets: List[float]) -> Dict[str, float]:
        if not rets:
            return {"trades": 0, "mean_ret_bps": 0.0, "sharpe": 0.0, "hit_rate": 0.0, "max_dd_pct": 0.0}
        arr = np.array(rets, dtype=float)
        active = arr[arr != 0.0]
        std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        periods_per_year = 252.0 / max(1, purge_bars)
        sharpe = float((arr.mean() / std) * np.sqrt(periods_per_year)) if std > 0 else 0.0
        equity = np.cumprod(1.0 + arr)
        peak = np.maximum.accumulate(equity)
        max_dd = float(((equity - peak) / peak).min() * 100.0)
        hit_rate = float((active > 0).mean()) if len(active) > 0 else 0.0
        return {
            "trades": int(len(active)),
            "mean_ret_bps": round(float(arr.mean() * 10_000.0), 2),
            "sharpe": round(sharpe, 3),
            "hit_rate": round(hit_rate, 3),
            "max_dd_pct": round(abs(max_dd), 2),
        }

    baseline = _stats(oos_baseline_rets)
    challenger = _stats(oos_challenger_rets)
    promote_recommended = (
        challenger["trades"] >= 15
        and challenger["sharpe"] > baseline["sharpe"] + 0.15
        and challenger["max_dd_pct"] <= baseline["max_dd_pct"]
        and challenger["mean_ret_bps"] > 0
    )

    return {
        "model_backend": model_used,
        "prob_threshold": prob_threshold,
        "baseline_oos": baseline,
        "challenger_oos": challenger,
        "promote_recommended": promote_recommended,
    }


def load_recent_trade_summary(config) -> Dict[str, Any]:
    """Summarize recent realized trades stored in SQLite."""
    try:
        db = DatabaseManager(config=config)
        trades = db.get_trade_history(limit=200)
        executed = [t for t in trades if t.executed]
        failed = [t for t in trades if not t.executed]
        by_symbol: Dict[str, int] = {}
        for t in executed:
            by_symbol[t.symbol] = by_symbol.get(t.symbol, 0) + 1
        return {
            "total_logged": len(trades),
            "executed": len(executed),
            "failed_or_skipped": len(failed),
            "top_symbols": sorted(by_symbol.items(), key=lambda kv: kv[1], reverse=True)[:10],
        }
    except Exception as e:
        return {"error": str(e)}


def synthesize_report_with_ollama(
    config,
    eval_results: Dict[str, Any],
    trade_summary: Dict[str, Any],
) -> str:
    """Use local Ollama (qwen2.5:14b) to write a concise Champion-Challenger post-mortem."""
    fallback = (
        f"# Local Trainer Report ({datetime.now().strftime('%Y-%m-%d %H:%M')})\n\n"
        f"## Recent Ledger Summary\n```json\n{json.dumps(trade_summary, indent=2)}\n```\n\n"
        f"## Purged Walk-Forward Meta-Labeling Results\n```json\n{json.dumps(eval_results, indent=2)}\n```\n"
    )

    ollama_cfg = getattr(config, "ollama", None)
    if not ollama_cfg:
        return fallback

    client = OllamaClient(
        base_url=ollama_cfg.base_url or "http://localhost:11434",
        model=ollama_cfg.model or "qwen2.5:14b",
        timeout=60.0,
    )
    if not client.is_available():
        logger.info("Local Ollama not running; saving deterministic markdown report.")
        return fallback

    prompt = (
        "Review this offline Champion-Challenger trading evaluation and live/paper ledger summary.\n"
        "Be strictly skeptical and quantitative. Never recommend promoting a model with insufficient "
        "out-of-sample trades or negative net expectancy.\n\n"
        f"Ledger Summary:\n{json.dumps(trade_summary, indent=2)}\n\n"
        f"Walk-Forward Evaluation:\n{json.dumps(eval_results, indent=2)}\n\n"
        "Write a concise Markdown report with:\n"
        "1. Executive verdict (Promote vs Hold)\n"
        "2. Key risks / failure modes observed\n"
        "3. Concrete next experiment for the backtester"
    )
    try:
        analysis = client.chat(
            prompt=prompt,
            system="You are a skeptical quantitative researcher reviewing out-of-sample results.",
            temperature=0.1,
            max_tokens=900,
        )
        return fallback + "\n## Local Ollama Analysis\n\n" + analysis + "\n"
    except Exception as e:
        logger.warning(f"Ollama post-mortem failed ({e}); keeping deterministic report.")
        return fallback


def main() -> None:
    parser = argparse.ArgumentParser(description="Local M4 Pro Champion-Challenger Trainer")
    parser.add_argument("--symbols", nargs="+", default=["SPY", "QQQ", "AAPL", "MSFT"])
    parser.add_argument("--horizon", type=int, default=5, help="Forward holding horizon in bars")
    parser.add_argument("--threshold", type=float, default=0.55, help="Meta-model probability threshold")
    parser.add_argument("--cost-bps", type=float, default=15.0, help="Round-trip slippage + fees in bps")
    args = parser.parse_args()

    config = get_config()
    from agents.data_agent import DataAgent

    data_agent = DataAgent(config=config)
    logger.info(f"Fetching historical 1Day bars for {args.symbols}...")
    market_data = data_agent.process(args.symbols, timeframe="1Day", limit=1000)

    per_symbol_results: Dict[str, Any] = {}
    for symbol, mdata in market_data.items():
        df = mdata.to_dataframe()
        if df.empty or len(df) < 250:
            per_symbol_results[symbol] = {"skipped": f"Insufficient bars ({len(df)})"}
            continue
        features = build_causal_features(df, horizon=args.horizon, cost_bps=args.cost_bps)
        per_symbol_results[symbol] = purged_walk_forward_eval(
            features,
            n_splits=4,
            purge_bars=args.horizon,
            prob_threshold=args.threshold,
        )

    trade_summary = load_recent_trade_summary(config)
    report_md = synthesize_report_with_ollama(config, per_symbol_results, trade_summary)

    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("state").mkdir(parents=True, exist_ok=True)
    report_path = Path("reports/challenger_report.md")
    candidate_path = Path("state/challenger_candidate.json")

    report_path.write_text(report_md)
    candidate_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(),
                "symbols": args.symbols,
                "horizon_bars": args.horizon,
                "prob_threshold": args.threshold,
                "cost_bps": args.cost_bps,
                "results": per_symbol_results,
            },
            indent=2,
        )
    )
    logger.info(f"Saved report to {report_path} and candidate summary to {candidate_path}")


if __name__ == "__main__":
    main()
