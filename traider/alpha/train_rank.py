"""Alpha ranking model: residualized forward returns → LightGBM regression / ranks."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.alpha.cv import purged_kfold_time_indices
from traider.alpha.panel_v4 import build_or_load_ticker_features
from traider.features.v4 import FEATURE_COLS, add_cross_sectional_ranks
from traider.logutil import get_logger, set_run_context

log = get_logger("traider.alpha.train_rank")


@dataclass
class AlphaRankResult:
    model_path: str
    metrics: dict[str, Any]
    feat_cols: list[str]


def _forward_residual_panel(
    tickers: list[str],
    data_dir: Path,
    *,
    lookback_days: int,
    horizon: int,
) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    for t in tickers:
        try:
            df = build_or_load_ticker_features(
                t,
                data_dir,
                lookback_days=lookback_days,
                # Rebuild when lookback asks for history older than the cache.
                max_lag=pd.Timedelta(days=1),
                force=False,
            )
        except Exception as e:
            log.warning("skip %s: %s", t, e)
            continue
        if len(df) < horizon + 200:
            continue
        part = df.copy()
        part["ticker"] = t
        close = part["close"].astype(float)
        fwd = close.shift(-horizon) / close - 1.0
        part["fwd_ret"] = fwd
        part["y_ret"] = fwd  # residualized later cross-sectionally
        usable = len(part) - horizon
        chunks.append(part.iloc[:usable])
    if not chunks:
        raise RuntimeError("empty ranking panel")
    panel = pd.concat(chunks, axis=0).sort_index()
    panel = add_cross_sectional_ranks(panel)
    # Residualize: subtract cross-sectional mean return at each timestamp.
    panel["y_ret"] = panel["fwd_ret"] - panel.groupby(level=0)["fwd_ret"].transform("mean")
    # Vol-scale residual (matches nested WF best config).
    if "atr_n" in panel.columns:
        panel["y_ret"] = panel["y_ret"] / panel["atr_n"].astype(float).clip(lower=1e-4)
    # Rank label within timestamp for lambdarank-style training targets
    panel["y_rank"] = panel.groupby(level=0)["y_ret"].rank(pct=True)
    return panel.dropna(subset=["y_ret", "y_rank"])


def _fit_regressor(X, y, X_va, y_va):
    try:
        import lightgbm as lgb

        dtr = lgb.Dataset(X, label=y)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr)
        params = {
            "objective": "regression",
            "metric": "l2",
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_data_in_leaf": 200,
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
            num_boost_round=400,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(40), lgb.log_evaluation(0)],
        )
        return model, "lightgbm"
    except Exception as e:
        log.warning("lgbm fallback: %s", e)
        from sklearn.ensemble import HistGradientBoostingRegressor

        model = HistGradientBoostingRegressor(
            max_depth=6, learning_rate=0.06, max_iter=250, min_samples_leaf=200, random_state=42
        )
        model.fit(X, y)
        return model, "sklearn_reg"


def _predict(model, backend: str, X: np.ndarray) -> np.ndarray:
    if backend == "lightgbm":
        return np.asarray(model.predict(X), dtype=np.float64)
    return np.asarray(model.predict(X), dtype=np.float64)


def _rank_ic(y: np.ndarray, p: np.ndarray, times: np.ndarray) -> float:
    df = pd.DataFrame({"y": y, "p": p, "t": times})
    ics = []
    for _, g in df.groupby("t"):
        if len(g) < 5:
            continue
        ics.append(float(g["y"].corr(g["p"], method="spearman")))
    ics = [x for x in ics if np.isfinite(x)]
    return float(np.mean(ics)) if ics else 0.0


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

    panel = _forward_residual_panel(
        tickers, data_dir, lookback_days=lookback_days, horizon=horizon
    )
    feat_cols = [c for c in FEATURE_COLS if c in panel.columns]
    feat_cols += [c for c in panel.columns if c.startswith("cs_rank_")]
    X = panel[feat_cols].to_numpy(np.float32)
    y = panel["y_rank"].to_numpy(np.float64)
    times = panel.index.to_numpy()

    from traider.data.holdout import holdout_cut_ts

    cut = holdout_cut_ts(pd.DatetimeIndex(panel.index), holdout_months)
    hold = (
        np.asarray(panel.index >= cut, dtype=bool)
        if cut is not None
        else np.zeros(len(panel), dtype=bool)
    )
    train_idx = np.where(~hold)[0]
    if len(train_idx) < 5000:
        raise RuntimeError("not enough non-holdout rows for ranking alpha")

    folds = purged_kfold_time_indices(
        times[train_idx], n_splits=n_splits, embargo_bars=horizon
    )
    fold_ics: list[float] = []
    for fi, (tr_rel, va_rel) in enumerate(folds):
        tr, va = train_idx[tr_rel], train_idx[va_rel]
        model, backend = _fit_regressor(X[tr], y[tr], X[va], y[va])
        p = _predict(model, backend, X[va])
        ic = _rank_ic(y[va], p, times[va])
        fold_ics.append(ic)
        log.info("fold=%s rank_ic=%.4f", fi, ic)

    cut80 = int(len(train_idx) * 0.8)
    tr, va = train_idx[:cut80], train_idx[cut80:]
    model, backend = _fit_regressor(X[tr], y[tr], X[va], y[va])
    metrics: dict[str, Any] = {
        "cv_rank_ic_mean": float(np.mean(fold_ics)) if fold_ics else 0.0,
        "cv_rank_ics": fold_ics,
        "backend": backend,
        "horizon": horizon,
        "holdout_months": holdout_months,
        "tickers": tickers,
        "n_features": len(feat_cols),
        "feat_cols": feat_cols,
        "val_rank_ic": _rank_ic(y[va], _predict(model, backend, X[va]), times[va]),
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
