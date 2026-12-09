"""End-to-end: alpha model → portfolio engine → holdout equity + leverage MC."""
from __future__ import annotations

import json
import os
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.alpha.panel_v4 import build_or_load_ticker_features
from traider.data.holdout import holdout_cut_ts
from traider.features.v4 import add_cross_sectional_ranks
from traider.logutil import get_logger, set_run_context
from traider.portfolio.engine import PortfolioEngine, backtest_alpha_portfolio
from traider.portfolio.leverage_mc import suggest_leverage

log = get_logger("traider.backtest.alpha_e2e")


def _load_bundle(path: Path) -> dict[str, Any]:
    import joblib

    return joblib.load(path)


def _predict_bundle(bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Score rows for classifier (proba) or rank/regression (raw score) bundles."""
    backend = str(bundle.get("backend", "lightgbm"))
    model = bundle["model"]
    # Rank / regression backends emit continuous scores (not class probabilities).
    if backend in {"lightgbm", "sklearn_reg", "numpy_reg"} or not hasattr(
        model, "predict_proba"
    ):
        p = np.asarray(model.predict(X), dtype=np.float64)
    else:
        p = np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)
    cal = bundle.get("calibrator")
    if cal is not None:
        p = np.asarray(cal.predict(p), dtype=np.float64)
    return p


def _panel_to_frames(
    panel: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray]]:
    frames: dict[str, pd.DataFrame] = {}
    scores: dict[str, np.ndarray] = {}
    for t, g in panel.groupby("ticker", sort=False):
        frames[str(t)] = g.drop(columns=["ticker", "score"], errors="ignore")
        scores[str(t)] = g["score"].to_numpy(np.float64)
    return frames, scores


def _build_scored_panel(
    model_path: Path,
    data_dir: Path,
    tickers: list[str],
    *,
    lookback_days: int,
) -> pd.DataFrame:
    bundle = _load_bundle(model_path)
    feat_cols = list(bundle.get("feat_cols") or [])
    if not feat_cols:
        raise RuntimeError("model bundle missing feat_cols")

    chunks: list[pd.DataFrame] = []
    for t in tickers:
        try:
            df = build_or_load_ticker_features(t, data_dir, lookback_days=lookback_days)
        except Exception as e:
            log.warning("skip %s: %s", t, e)
            continue
        part = df.copy()
        part["ticker"] = t
        chunks.append(part)
    if len(chunks) < 2:
        raise RuntimeError("need >=2 tickers with features for e2e")

    panel = pd.concat(chunks, axis=0).sort_index()
    panel = add_cross_sectional_ranks(panel)
    missing = [c for c in feat_cols if c not in panel.columns]
    if missing:
        raise RuntimeError(f"panel missing feat cols: {missing[:8]}")

    X = panel[feat_cols].to_numpy(np.float32)
    panel = panel.copy()
    panel["score"] = _predict_bundle(bundle, X)
    return panel


def _slice_panel(
    panel: pd.DataFrame, start: pd.Timestamp | None, end: pd.Timestamp | None
) -> pd.DataFrame:
    out = panel
    if start is not None:
        out = out.loc[out.index >= start]
    if end is not None:
        out = out.loc[out.index < end]
    return out


def run_alpha_e2e_holdout(
    model_path: str | Path,
    data_dir: str | Path,
    tickers: list[str],
    *,
    lookback_days: int = 900,
    holdout_months: int = 6,
    out_dir: str | Path | None = None,
    allow_short: bool = False,
    leverage: float = 1.0,
    engine_kwargs: dict[str, Any] | None = None,
    sweep: bool = False,
    tune_months: int = 3,
) -> dict[str, Any]:
    set_run_context("alpha_e2e", stage="holdout_backtest")
    data_dir = Path(data_dir)
    model_path = Path(model_path)
    panel = _build_scored_panel(
        model_path, data_dir, tickers, lookback_days=lookback_days
    )
    cut = holdout_cut_ts(pd.DatetimeIndex(pd.to_datetime(panel.index)), holdout_months)
    # Always write a unique run under logs/sims/ for the UI registry.
    sims_root = Path(os.environ.get("LOG_DIR", "logs/traider")).parent / "sims"
    sims_root.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.utcnow().strftime("%Y%m%dT%H%M%SZ")
    run_id = f"sim_{stamp}"
    out = Path(out_dir) if out_dir else (sims_root / run_id)
    out.mkdir(parents=True, exist_ok=True)

    hold_panel = _slice_panel(panel, cut, None) if cut is not None else panel
    if hold_panel.empty:
        raise RuntimeError("holdout panel empty")

    if sweep:
        # Tune on the months immediately before holdout; never on holdout.
        if cut is None:
            raise RuntimeError("sweep needs holdout_months > 0")
        tune_start = (pd.Timestamp(cut) - pd.DateOffset(months=int(tune_months))).normalize()
        tune_panel = _slice_panel(panel, tune_start, cut)
        if len(tune_panel) < 500:
            raise RuntimeError("tune window too small")
        best_cfg = _sweep_configs(tune_panel, leverage=leverage, out=out)
        cfg = dict(best_cfg)
        lev = float(cfg.pop("leverage", leverage))
        eng = PortfolioEngine(leverage=lev, weight_eps=0.05, **cfg)
        frames, scores = _panel_to_frames(hold_panel)
        metrics = backtest_alpha_portfolio(
            frames, scores, tickers=list(frames.keys()), engine=eng, out_dir=out
        )
        metrics["sweep_cfg"] = {**cfg, "leverage": lev}
        metrics["tune_window"] = {
            "start": str(tune_start),
            "end": str(cut),
            "rows": int(len(tune_panel)),
        }
        return _finalize(metrics, out, model_path, cut, allow_short=eng.allow_short)

    kw = dict(engine_kwargs or {})
    kw.setdefault("allow_short", allow_short)
    kw.setdefault("leverage", float(leverage))
    eng = PortfolioEngine(**kw)
    frames, scores = _panel_to_frames(hold_panel)
    metrics = backtest_alpha_portfolio(
        frames, scores, tickers=list(frames.keys()), engine=eng, out_dir=out
    )
    return _finalize(metrics, out, model_path, cut, allow_short=eng.allow_short)


def _finalize(
    metrics: dict[str, Any],
    out: Path,
    model_path: Path,
    cut: Any,
    *,
    allow_short: bool,
) -> dict[str, Any]:
    trade_rets: list[float] = []
    eq_path = out / "equity.parquet"
    if eq_path.exists():
        eq = pd.read_parquet(eq_path)["equity"].to_numpy(np.float64)
        if len(eq) > 2:
            trade_rets = (eq[1:] / eq[:-1] - 1.0).tolist()
    lev = suggest_leverage(trade_rets)
    metrics["leverage_mc"] = lev
    metrics["suggested_leverage"] = lev.get("leverage")
    metrics["model_path"] = str(model_path)
    metrics["holdout_cut"] = str(cut) if cut is not None else None
    metrics["allow_short"] = allow_short
    metrics["n_tickers"] = len(metrics.get("tickers") or [])
    metrics["run_dir"] = str(out)
    metrics["run_id"] = out.name
    metrics["created_at"] = pd.Timestamp.utcnow().isoformat()
    (out / "e2e_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # Mirror latest into classic path for convenience
    latest = out.parent.parent / "backtest_alpha_holdout"
    if out.parent.name == "sims":
        latest.mkdir(parents=True, exist_ok=True)
        (latest / "e2e_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if eq_path.exists():
            import shutil

            shutil.copy2(eq_path, latest / "equity.parquet")
            if (out / "trades.parquet").exists():
                shutil.copy2(out / "trades.parquet", latest / "trades.parquet")
    log.info(
        "e2e ret=%.3f sharpe=%.2f mdd=%.3f trades=%s lev=%.2f run=%s",
        metrics.get("ret", 0),
        metrics.get("sharpe", 0),
        metrics.get("max_dd", 0),
        metrics.get("n_trades", 0),
        lev.get("leverage", 1),
        out.name,
    )
    return metrics


def _score_cfg(m: dict[str, Any], *, target_ret: float = 0.70) -> float:
    """Prefer configs that approach target_ret with controlled DD."""
    sharpe = float(m.get("sharpe") or 0.0)
    ret = float(m.get("ret") or 0.0)
    mdd = float(m.get("max_dd") or 0.0)
    trades = float(m.get("n_trades") or 0.0)
    if mdd < -0.55:
        return -999.0
    # Heavy reward for getting near / above target; still value Sharpe.
    gap = abs(ret - target_ret)
    over = max(0.0, ret - target_ret)
    return (
        8.0 * ret
        + 1.5 * sharpe
        - 4.0 * gap
        + 2.0 * over
        + 0.5 * mdd  # mdd negative → penalty
        - 0.00001 * trades
    )


def _sweep_configs(
    tune_panel: pd.DataFrame, *, leverage: float, out: Path
) -> dict[str, Any]:
    frames, scores = _panel_to_frames(tune_panel)
    tickers = list(frames.keys())
    # Aggressive LS equal-weight book + leverage ladder (gross exposure).
    grid = {
        "enter_th": [0.40],
        "exit_th": [0.35],
        "topk_long": [1, 2],
        "rebalance_every": [54],
        "max_w": [2.0, 4.0],
        "allow_short": [True],
        "topk_short": [1, 2],
        "min_edge": [0.0],
        "rank_mode": [True],
        "min_cs_pct": [0.70, 0.85],
        "equal_weight": [True],
        "ignore_regime": [True],
        "leverage": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    }
    keys = list(grid.keys())
    rows: list[dict[str, Any]] = []
    best_cfg: dict[str, Any] | None = None
    best_score = -1e18

    for vals in product(*(grid[k] for k in keys)):
        cfg = dict(zip(keys, vals))
        if cfg["exit_th"] >= cfg["enter_th"]:
            continue
        lev = float(cfg.pop("leverage"))
        # Outer CLI leverage is unused when cfg carries its own.
        _ = leverage
        eng = PortfolioEngine(leverage=lev, weight_eps=0.05, **cfg)
        try:
            m = backtest_alpha_portfolio(frames, scores, tickers=tickers, engine=eng)
        except Exception as e:
            log.warning("sweep_skip %s: %s", cfg, e)
            continue
        row = {
            **cfg,
            "leverage": lev,
            "ret": m["ret"],
            "sharpe": m["sharpe"],
            "max_dd": m["max_dd"],
            "n_trades": m["n_trades"],
            "score": _score_cfg(m, target_ret=0.70),
        }
        rows.append(row)
        if row["score"] > best_score:
            best_score = row["score"]
            best_cfg = {**cfg, "leverage": lev}

    rows.sort(key=lambda r: r["score"], reverse=True)
    (out / "sweep_tune_results.json").write_text(
        json.dumps(rows[:40], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if best_cfg is None:
        raise RuntimeError("sweep produced no configs")
    log.info("tune_best score=%.3f cfg=%s top=%s", best_score, best_cfg, rows[:3])
    return best_cfg
