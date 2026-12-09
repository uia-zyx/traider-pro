"""Per-ticker time-series alpha: one model per stock (no cross-sectional ranks)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.alpha.cv import forward_label_folds, holdout_label_split, validation_metadata
from traider.alpha.panel_v4 import build_or_load_ticker_features
from traider.alpha.train_rank import _fit_regressor, _predict
from traider.data.holdout import holdout_cut_ts
from traider.features.v4 import FEATURE_COLS
from traider.logutil import get_logger, set_run_context

log = get_logger("traider.alpha.train_ts")


@dataclass
class AlphaTsResult:
    model_path: str
    metrics: dict[str, Any]
    feat_cols: list[str]
    ticker_paths: dict[str, str]


def _ts_ic(y: np.ndarray, p: np.ndarray) -> float:
    """Spearman IC over the full series (single-name friendly)."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(p)
    if int(mask.sum()) < 30:
        return 0.0
    s = pd.Series(y[mask]).corr(pd.Series(p[mask]), method="spearman")
    return float(s) if np.isfinite(s) else 0.0


def _build_ticker_frame(
    ticker: str,
    data_dir: Path,
    *,
    lookback_days: int,
    horizon: int,
) -> tuple[pd.DataFrame, list[str]]:
    df = build_or_load_ticker_features(
        ticker,
        data_dir,
        lookback_days=lookback_days,
        max_lag=pd.Timedelta(days=1),
        force=False,
    )
    if len(df) < horizon + 300:
        raise RuntimeError(f"{ticker}: too few bars ({len(df)})")
    part = df.copy()
    close = part["close"].astype(float)
    next_open = part["open"].astype(float).shift(-1)
    fwd = (close.shift(-horizon) / next_open - 1.0).replace([np.inf, -np.inf], np.nan)
    # A prior forward return is available only after its full horizon elapsed.
    roll = fwd.shift(horizon).rolling(max(horizon * 5, 200), min_periods=max(horizon, 50)).mean()
    y = fwd - roll
    if "atr_n" in part.columns:
        y = y / part["atr_n"].astype(float).clip(lower=1e-4)
    part["y"] = y
    part["label_end"] = part.index.to_series().shift(-horizon)
    feat_cols = [c for c in FEATURE_COLS if c in part.columns]
    if len(feat_cols) < 8:
        raise RuntimeError(f"{ticker}: missing features")
    return part, feat_cols


def train_alpha_ts_one(
    ticker: str,
    data_dir: str | Path,
    out_dir: str | Path,
    *,
    lookback_days: int = 900,
    horizon: int = 54,
    holdout_months: int = 6,
    n_splits: int = 4,
    run_name: str | None = None,
) -> dict[str, Any]:
    """Train a single-name regression model. Returns bundle dict + metrics."""
    ticker = str(ticker).upper()
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = run_name or f"alpha_ts_{ticker.lower()}"

    if horizon < 1:
        raise ValueError("time-series horizon must be positive")
    frame, feat_cols = _build_ticker_frame(
        ticker, data_dir, lookback_days=lookback_days, horizon=horizon
    )
    X = frame[feat_cols].to_numpy(np.float32)
    y = frame["y"].to_numpy(np.float64)
    times = pd.DatetimeIndex(frame.index)
    label_end = pd.DatetimeIndex(frame["label_end"]).where(np.isfinite(y))
    cut = holdout_cut_ts(times, holdout_months)
    if cut is None and holdout_months > 0:
        raise RuntimeError(f"{ticker}: market history is too short for the requested holdout")
    train, hold = holdout_label_split(times, label_end, cut)
    if holdout_months > 0 and not hold.any():
        raise RuntimeError(f"{ticker}: no complete labels in requested holdout")
    train_idx = np.flatnonzero(train)
    min_rows = 2000
    if len(train_idx) < min_rows:
        raise RuntimeError(
            f"{ticker}: not enough non-holdout rows ({len(train_idx)} < {min_rows})"
        )

    folds = forward_label_folds(times[train_idx], label_end[train_idx], n_splits=n_splits)
    fold_ics: list[float] = []
    min_leaf = 80 if len(train_idx) > 8000 else 40
    for fi, (tr_rel, va_rel) in enumerate(folds):
        tr, va = train_idx[tr_rel], train_idx[va_rel]
        model, backend = _fit_regressor(
            X[tr], y[tr], min_leaf=min_leaf, rounds=500, leaves=48
        )
        p = _predict(model, backend, X[va])
        ic = _ts_ic(y[va], p)
        fold_ics.append(ic)
        log.info("%s fold=%s ts_ic=%.4f n=%s", ticker, fi, ic, len(va))

    model, backend = _fit_regressor(
        X[train_idx], y[train_idx], min_leaf=min_leaf, rounds=500, leaves=48
    )
    metrics: dict[str, Any] = {
        **validation_metadata(times[train_idx], label_end[train_idx], cut),
        "mode": "per_ticker",
        "ticker": ticker,
        "cv_ts_ic_mean": float(np.mean(fold_ics)) if fold_ics else 0.0,
        "cv_ts_ics": fold_ics,
        "val_ts_ic": fold_ics[-1],
        "backend": backend,
        "horizon": horizon,
        "holdout_months": holdout_months,
        "n_features": len(feat_cols),
        "feat_cols": feat_cols,
        "n_train": int(len(train_idx)),
        "n_total": int(len(frame)),
    }
    if hold.any():
        p_ho = _predict(model, backend, X[hold])
        metrics["holdout_ts_ic"] = _ts_ic(y[hold], p_ho)
        metrics["holdout_n"] = int(hold.sum())
        log.info("%s holdout ts_ic=%.4f", ticker, metrics["holdout_ts_ic"])

    import joblib

    bundle = {
        "model": model,
        "backend": backend,
        "feat_cols": feat_cols,
        "mode": "single_ticker",
        "ticker": ticker,
        "meta": metrics,
    }
    path = out_dir / f"{name}.joblib"
    joblib.dump(bundle, path)
    (out_dir / f"{name}.meta.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {"path": str(path), "bundle": bundle, "metrics": metrics, "feat_cols": feat_cols}


def train_alpha_ts(
    tickers: list[str],
    data_dir: str | Path,
    out_dir: str | Path,
    *,
    lookback_days: int = 900,
    horizon: int = 54,
    holdout_months: int = 6,
    n_splits: int = 4,
    run_name: str = "alpha_ts_per_ticker",
) -> AlphaTsResult:
    """Train one model per ticker; write a per_ticker wrapper joblib for scoring."""
    set_run_context(run_name, stage="alpha_ts")
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models: dict[str, Any] = {}
    ticker_paths: dict[str, str] = {}
    per_metrics: dict[str, Any] = {}
    feat_cols_ref: list[str] | None = None

    for t in [str(x).upper() for x in tickers if x]:
        log.info("train_ts ticker=%s", t)
        one = train_alpha_ts_one(
            t,
            data_dir,
            out_dir,
            lookback_days=lookback_days,
            horizon=horizon,
            holdout_months=holdout_months,
            n_splits=n_splits,
            run_name=f"{run_name}_{t.lower()}",
        )
        b = one["bundle"]
        models[t] = {
            "model": b["model"],
            "backend": b["backend"],
            "feat_cols": b["feat_cols"],
            "ticker": t,
        }
        ticker_paths[t] = one["path"]
        per_metrics[t] = one["metrics"]
        if feat_cols_ref is None:
            feat_cols_ref = list(one["feat_cols"])

    if not models:
        raise RuntimeError("no per-ticker models trained")

    ics = [
        float(m.get("cv_ts_ic_mean") or 0.0)
        for m in per_metrics.values()
        if isinstance(m, dict)
    ]
    hold_ics = [
        float(m["holdout_ts_ic"])
        for m in per_metrics.values()
        if isinstance(m, dict) and "holdout_ts_ic" in m
    ]
    metrics: dict[str, Any] = {
        "mode": "per_ticker",
        "tickers": list(models.keys()),
        "per_ticker": per_metrics,
        "cv_ts_ic_mean": float(np.mean(ics)) if ics else 0.0,
        "holdout_ts_ic_mean": float(np.mean(hold_ics)) if hold_ics else None,
        "horizon": horizon,
        "holdout_months": holdout_months,
        "n_features": len(feat_cols_ref or []),
        "feat_cols": feat_cols_ref or [],
        "ticker_paths": ticker_paths,
    }

    import joblib

    wrapper = {
        "mode": "per_ticker",
        "backend": "per_ticker",
        "models": models,
        "feat_cols": feat_cols_ref or [],
        "meta": metrics,
    }
    path = out_dir / f"{run_name}.joblib"
    joblib.dump(wrapper, path)
    (out_dir / f"{run_name}.meta.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "mode": "per_ticker",
                "wrapper": path.name,
                "models": {k: Path(v).name for k, v in ticker_paths.items()},
                "metrics_summary": {
                    "cv_ts_ic_mean": metrics["cv_ts_ic_mean"],
                    "holdout_ts_ic_mean": metrics["holdout_ts_ic_mean"],
                },
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return AlphaTsResult(str(path), metrics, feat_cols_ref or [], ticker_paths)
