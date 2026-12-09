"""Alpha ranking model: residualized forward returns → LightGBM regression / ranks."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.alpha.cv import forward_label_folds, holdout_label_split, validation_metadata
from traider.alpha.rank_labels import build_rank_panel, rank_labels
from traider.data.holdout import holdout_cut_ts
from traider.features.v4 import FEATURE_COLS
from traider.logutil import get_logger, set_run_context

log = get_logger("traider.alpha.train_rank")


@dataclass
class AlphaRankResult:
    model_path: str
    metrics: dict[str, Any]
    feat_cols: list[str]


def _fit_regressor(X, y, *, min_leaf: int = 200, rounds: int = 400, leaves: int = 63):
    try:
        import lightgbm as lgb
    except ImportError as e:
        log.warning("lgbm fallback: %s", e)
        from sklearn.ensemble import HistGradientBoostingRegressor

        model = HistGradientBoostingRegressor(
            max_depth=6, learning_rate=0.06, max_iter=250, min_samples_leaf=max(20, min_leaf), random_state=42
        )
        model.fit(X, y)
        return model, "sklearn_reg"
    else:
        dtr = lgb.Dataset(X, label=y)
        params = {
            "objective": "regression",
            "metric": "l2",
            "learning_rate": 0.05,
            "num_leaves": leaves,
            "min_data_in_leaf": min_leaf,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "verbosity": -1,
            "seed": 42,
            "num_threads": 8,
        }
        model = lgb.train(params, dtr, num_boost_round=rounds)
        return model, "lightgbm"


def _predict(model, backend: str, X: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(X), dtype=np.float64)


def _rank_ic(y: np.ndarray, p: np.ndarray, times: np.ndarray) -> float:
    data = pd.DataFrame({"y": y, "p": p, "t": times}).dropna()
    ranks = data.groupby("t")[["y", "p"]].rank()
    by_time = ranks.groupby(data["t"])
    centered = ranks - by_time.transform("mean")
    var = centered.pow(2).groupby(data["t"]).sum()
    cov = (centered["y"] * centered["p"]).groupby(data["t"]).sum()
    denom = np.sqrt(var["y"] * var["p"])
    ics = cov.loc[(denom > 0) & (by_time.size() >= 3)] / denom
    return float(ics.mean()) if ics.notna().any() else 0.0


def train_alpha_rank(
    tickers: list[str],
    data_dir: str | Path,
    out_dir: str | Path,
    *,
    lookback_days: int = 900,
    horizon: int = 54,
    holdout_months: int = 6,
    n_splits: int = 5,
    run_name: str = "alpha_rank_v3",
) -> AlphaRankResult:
    set_run_context(run_name, stage="alpha_rank")
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if horizon < 1:
        raise ValueError("ranking horizon must be positive")
    panel = build_rank_panel(
        tickers, data_dir, lookback_days=lookback_days, horizons=(horizon,)
    )
    feat_cols = [c for c in FEATURE_COLS if c in panel.columns]
    feat_cols += [c for c in panel.columns if c.startswith("cs_rank_")]
    X = panel[feat_cols].to_numpy(np.float32)
    _, y, label_end = rank_labels(panel, horizon)
    times = pd.DatetimeIndex(panel.index)
    cut = holdout_cut_ts(times, holdout_months)
    if cut is None and holdout_months > 0:
        raise RuntimeError("not enough market history for the requested alpha holdout")
    train, hold = holdout_label_split(times, label_end, cut)
    if holdout_months > 0 and not hold.any():
        raise RuntimeError("requested ranking holdout has no complete labels")
    train_idx = np.flatnonzero(train)
    if len(train_idx) < 5000:
        raise RuntimeError("not enough non-holdout rows for ranking alpha")

    folds = forward_label_folds(times[train_idx], label_end[train_idx], n_splits=n_splits)
    fold_ics: list[float] = []
    for fi, (tr_rel, va_rel) in enumerate(folds):
        tr, va = train_idx[tr_rel], train_idx[va_rel]
        model, backend = _fit_regressor(X[tr], y[tr])
        p = _predict(model, backend, X[va])
        ic = _rank_ic(y[va], p, times[va])
        fold_ics.append(ic)
        log.info("fold=%s rank_ic=%.4f", fi, ic)

    model, backend = _fit_regressor(X[train_idx], y[train_idx])
    metrics: dict[str, Any] = {
        **validation_metadata(times[train_idx], label_end[train_idx], cut),
        "cv_rank_ic_mean": float(np.mean(fold_ics)) if fold_ics else 0.0,
        "cv_rank_ics": fold_ics,
        "backend": backend,
        "horizon": horizon,
        "holdout_months": holdout_months,
        "tickers": panel["ticker"].unique().tolist(),
        "n_features": len(feat_cols),
        "feat_cols": feat_cols,
        "val_rank_ic": fold_ics[-1],
    }
    if hold.any():
        p_ho = _predict(model, backend, X[hold])
        metrics["holdout_rank_ic"] = _rank_ic(y[hold], p_ho, times[hold])
        log.info("holdout rank_ic=%.4f", metrics["holdout_rank_ic"])

    import joblib

    path = out_dir / f"{run_name}.joblib"
    joblib.dump(
        {"model": model, "backend": backend, "feat_cols": feat_cols, "meta": metrics},
        path,
    )
    (out_dir / f"{run_name}.meta.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return AlphaRankResult(str(path), metrics, feat_cols)
