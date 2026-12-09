"""Alpha v2: purged CV, uniqueness weights, holdout report, optional Optuna."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from traider.alpha.cv import purged_kfold_indices, purged_kfold_time_indices
from traider.alpha.panel_v4 import build_alpha_panel_v4
from traider.logutil import get_logger, set_run_context

log = get_logger("traider.alpha.train_v2")


@dataclass
class AlphaV2Result:
    model_path: str
    backend: str
    metrics: dict[str, Any]
    feat_cols: list[str]


def _fit_lgbm_params(X, y, w, X_va, y_va, w_va, *, params: dict[str, Any] | None = None):
    try:
        import lightgbm as lgb

        pos = max(float(y.mean()), 1e-6)
        spw = (1.0 - pos) / pos
        dtr = lgb.Dataset(X, label=y, weight=w)
        dva = lgb.Dataset(X_va, label=y_va, weight=w_va, reference=dtr)
        p = {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_data_in_leaf": 200,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "scale_pos_weight": min(spw, 40.0),
            "verbosity": -1,
            "seed": 42,
            "num_threads": 8,
        }
        if params:
            for k, v in params.items():
                if k == "num_boost_round":
                    continue
                p[k] = v
        rounds = int((params or {}).get("num_boost_round", 500))
        model = lgb.train(
            p,
            dtr,
            num_boost_round=rounds,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(max(20, rounds // 10)), lgb.log_evaluation(0)],
        )
        return model, "lightgbm"
    except Exception as e:
        log.warning("lightgbm_fallback: %s", e)
        from sklearn.ensemble import HistGradientBoostingClassifier

        model = HistGradientBoostingClassifier(
            max_depth=6, learning_rate=0.06, max_iter=250, min_samples_leaf=200, random_state=42
        )
        model.fit(X, y, sample_weight=w)
        return model, "sklearn_hgb"


def _fit_lgbm(X, y, w, X_va, y_va, w_va):
    return _fit_lgbm_params(X, y, w, X_va, y_va, w_va, params=None)


def _predict(model, backend: str, X: np.ndarray) -> np.ndarray:
    if backend == "lightgbm":
        return np.asarray(model.predict(X), dtype=np.float64)
    return np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)


def _clf_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    y = y.astype(int)
    out = {"n": float(len(y)), "pos_rate": float(y.mean()) if len(y) else 0.0}
    if len(y) < 10 or len(np.unique(y)) < 2:
        out.update({"auc": 0.5, "ap": out["pos_rate"], "brier": 1.0})
        return out
    out["auc"] = float(roc_auc_score(y, p))
    out["ap"] = float(average_precision_score(y, p))
    out["brier"] = float(brier_score_loss(y, p))
    return out


def _decile_net(y_ret: np.ndarray, p: np.ndarray, fee: float = 0.0006) -> dict[str, float]:
    """Mean net return of top decile by score (long when taken)."""
    if len(p) < 50:
        return {"top_decile_net": 0.0, "bottom_decile_net": 0.0, "spread": 0.0}
    order = np.argsort(p)
    k = max(1, len(p) // 10)
    top = y_ret[order[-k:]] - fee
    bot = y_ret[order[:k]] - fee
    return {
        "top_decile_net": float(np.nanmean(top)),
        "bottom_decile_net": float(np.nanmean(bot)),
        "spread": float(np.nanmean(top) - np.nanmean(bot)),
    }


def train_alpha_v2(
    tickers: list[str],
    data_dir: str | Path,
    out_dir: str | Path,
    *,
    lookback_days: int = 900,
    pt_atr: float = 2.0,
    sl_atr: float = 1.0,
    max_horizon: int = 54,
    holdout_months: int = 6,
    n_splits: int = 5,
    run_name: str = "alpha_v2",
    fee_rt: float = 0.0006,
    lgbm_params: dict[str, Any] | None = None,
) -> AlphaV2Result:
    set_run_context(run_name, stage="alpha_v2")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pack = build_alpha_panel_v4(
        tickers,
        data_dir,
        lookback_days=lookback_days,
        pt_atr=pt_atr,
        sl_atr=sl_atr,
        max_horizon=max_horizon,
        holdout_months=holdout_months,
    )
    X, y, w, ret = pack["X"], pack["y"], pack["w"], pack["ret"]
    hold = np.asarray(pack["in_holdout"], dtype=bool)
    feat_cols = list(pack["feat_cols"])

    train_idx = np.where(~hold)[0]
    if len(train_idx) < 5000:
        raise RuntimeError("not enough non-holdout rows")

    # Purged CV on non-holdout: embargo in unique timestamps (not panel rows).
    panel_index = pack["panel"].index
    train_times = np.asarray(panel_index[train_idx])
    try:
        folds = purged_kfold_time_indices(
            train_times, n_splits=n_splits, embargo_bars=max_horizon
        )
    except ValueError:
        folds = purged_kfold_indices(
            len(train_idx), n_splits=n_splits, embargo=max_horizon
        )
    oof = np.full(len(train_idx), np.nan)
    fold_metrics: list[dict[str, Any]] = []
    last_model = None
    backend = "lightgbm"

    for fi, (tr_rel, va_rel) in enumerate(folds):
        tr = train_idx[tr_rel]
        va = train_idx[va_rel]
        model, backend = _fit_lgbm_params(
            X[tr], y[tr], w[tr], X[va], y[va], w[va], params=lgbm_params
        )
        p = _predict(model, backend, X[va])
        oof[va_rel] = p
        m = _clf_metrics(y[va], p)
        m.update(_decile_net(ret[va], p, fee=fee_rt))
        m["fold"] = fi
        fold_metrics.append(m)
        last_model = model
        log.info(
            "fold=%s auc=%.3f top_decile_net=%.4f",
            fi,
            m["auc"],
            m["top_decile_net"],
        )

    # Refit on all non-holdout
    # Use last fold's hyperparams via full train/val split 80/20 time
    cut = int(len(train_idx) * 0.8)
    tr, va = train_idx[:cut], train_idx[cut:]
    model, backend = _fit_lgbm_params(
        X[tr], y[tr], w[tr], X[va], y[va], w[va], params=lgbm_params
    )

    # Calibrate on OOF
    calibrator = None
    try:
        from sklearn.isotonic import IsotonicRegression

        mask = np.isfinite(oof)
        if mask.sum() > 1000 and len(np.unique(y[train_idx[mask]])) > 1:
            calibrator = IsotonicRegression(out_of_bounds="clip")
            calibrator.fit(oof[mask], y[train_idx[mask]])
    except Exception as e:
        log.warning("calibration_skip: %s", e)

    def _cal(p: np.ndarray) -> np.ndarray:
        if calibrator is None:
            return p
        return np.asarray(calibrator.predict(p), dtype=np.float64)

    p_va = _cal(_predict(model, backend, X[va]))
    metrics: dict[str, Any] = {
        "cv_folds": fold_metrics,
        "cv_auc_mean": float(np.mean([m["auc"] for m in fold_metrics])),
        "cv_top_decile_net_mean": float(np.mean([m["top_decile_net"] for m in fold_metrics])),
        "val": {**_clf_metrics(y[va], p_va), **_decile_net(ret[va], p_va, fee=fee_rt)},
        "backend": backend,
        "feature_version": pack["meta"]["feature_version"],
        "pt_atr": pt_atr,
        "sl_atr": sl_atr,
        "max_horizon": max_horizon,
        "holdout_months": holdout_months,
        "tickers": tickers,
        "n_features": len(feat_cols),
        "feat_cols": feat_cols,
    }
    if hold.any():
        p_ho = _cal(_predict(model, backend, X[hold]))
        metrics["holdout"] = {
            **_clf_metrics(y[hold], p_ho),
            **_decile_net(ret[hold], p_ho, fee=fee_rt),
        }
        log.info(
            "holdout auc=%.3f top_decile_net=%.4f",
            metrics["holdout"]["auc"],
            metrics["holdout"]["top_decile_net"],
        )

    import joblib

    path = out_dir / f"{run_name}.joblib"
    joblib.dump(
        {
            "model": model,
            "calibrator": calibrator,
            "backend": backend,
            "feat_cols": feat_cols,
            "meta": metrics,
        },
        path,
    )
    (out_dir / f"{run_name}.meta.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return AlphaV2Result(str(path), backend, metrics, feat_cols)
