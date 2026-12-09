"""Per-ticker time-series alpha: one model per stock (no cross-sectional ranks)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.alpha.cv import purged_kfold_time_indices
from traider.alpha.panel_v4 import build_or_load_ticker_features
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


def _fit_regressor(X, y, X_va, y_va, *, min_leaf: int = 80):
    try:
        import lightgbm as lgb

        dtr = lgb.Dataset(X, label=y)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr)
        params = {
            "objective": "regression",
            "metric": "l2",
            "learning_rate": 0.05,
            "num_leaves": 48,
            "min_data_in_leaf": int(min_leaf),
            "feature_fraction": 0.85,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "verbosity": -1,
            "seed": 42,
            "num_threads": 8,
        }
        model = lgb.train(
            params,
            dtr,
            num_boost_round=500,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
        )
        return model, "lightgbm"
    except Exception as e:
        log.warning("lgbm fallback: %s", e)
        from sklearn.ensemble import HistGradientBoostingRegressor

        model = HistGradientBoostingRegressor(
            max_depth=6,
            learning_rate=0.06,
            max_iter=300,
            min_samples_leaf=max(20, min_leaf // 2),
            random_state=42,
        )
        model.fit(X, y)
        return model, "sklearn_reg"


def _predict(model, backend: str, X: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(X), dtype=np.float64)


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
    fwd = close.shift(-horizon) / close - 1.0
    # Own-history residual: subtract rolling mean of fwd (causal via shift).
    roll = fwd.shift(1).rolling(max(horizon * 5, 200), min_periods=max(horizon, 50)).mean()
    y = fwd - roll
    if "atr_n" in part.columns:
        y = y / part["atr_n"].astype(float).clip(lower=1e-4)
    part["y"] = y
    usable = len(part) - horizon
    part = part.iloc[:usable].dropna(subset=["y"])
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

    frame, feat_cols = _build_ticker_frame(
        ticker, data_dir, lookback_days=lookback_days, horizon=horizon
    )
    X = frame[feat_cols].to_numpy(np.float32)
    y = frame["y"].to_numpy(np.float64)
    times = frame.index.to_numpy()

    from traider.data.holdout import holdout_cut_ts

    cut = holdout_cut_ts(pd.DatetimeIndex(frame.index), holdout_months)
    hold = (
        np.asarray(frame.index >= cut, dtype=bool)
        if cut is not None
        else np.zeros(len(frame), dtype=bool)
    )
    train_idx = np.where(~hold)[0]
    min_rows = 2000
    if len(train_idx) < min_rows:
        raise RuntimeError(
            f"{ticker}: not enough non-holdout rows ({len(train_idx)} < {min_rows})"
        )

    folds = purged_kfold_time_indices(
        times[train_idx], n_splits=n_splits, embargo_bars=horizon
    )
    fold_ics: list[float] = []
    min_leaf = 80 if len(train_idx) > 8000 else 40
    for fi, (tr_rel, va_rel) in enumerate(folds):
        tr, va = train_idx[tr_rel], train_idx[va_rel]
        model, backend = _fit_regressor(
            X[tr], y[tr], X[va], y[va], min_leaf=min_leaf
        )
        p = _predict(model, backend, X[va])
        ic = _ts_ic(y[va], p)
        fold_ics.append(ic)
        log.info("%s fold=%s ts_ic=%.4f n=%s", ticker, fi, ic, len(va))

    cut80 = int(len(train_idx) * 0.8)
    tr, va = train_idx[:cut80], train_idx[cut80:]
    model, backend = _fit_regressor(X[tr], y[tr], X[va], y[va], min_leaf=min_leaf)
    p_va = _predict(model, backend, X[va])
    metrics: dict[str, Any] = {
        "mode": "per_ticker",
        "ticker": ticker,
        "cv_ts_ic_mean": float(np.mean(fold_ics)) if fold_ics else 0.0,
        "cv_ts_ics": fold_ics,
        "val_ts_ic": _ts_ic(y[va], p_va),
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
