"""Alpha v2: purged CV, uniqueness weights, holdout report, optional Optuna."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.alpha.cv import forward_label_folds, validation_metadata
from traider.alpha.panel_v4 import build_alpha_panel_v4, partition_weights
from traider.logutil import get_logger, set_run_context

log = get_logger("traider.alpha.train_v2")


@dataclass
class AlphaV2Result:
    model_path: str
    backend: str
    metrics: dict[str, Any]
    feat_cols: list[str]


def _fit_lgbm_params(X, y, w, *, params: dict[str, Any] | None = None):
    try:
        import lightgbm as lgb
    except ImportError as e:
        log.warning("lightgbm_fallback: %s", e)
        from sklearn.ensemble import HistGradientBoostingClassifier

        model = HistGradientBoostingClassifier(
            max_depth=6, learning_rate=0.06, max_iter=250, min_samples_leaf=200, random_state=42
        )
        model.fit(X, y, sample_weight=w)
        return model, "sklearn_hgb"
    else:
        pos = max(float(y.mean()), 1e-6)
        spw = (1.0 - pos) / pos
        dtr = lgb.Dataset(X, label=y, weight=w)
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
        model = lgb.train(p, dtr, num_boost_round=rounds)
        return model, "lightgbm"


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


def _decile_net(y_ret: np.ndarray, p: np.ndarray, times: pd.DatetimeIndex, fee: float) -> dict[str, float]:
    """Cross-sectional label-return proxy, using scores observable at each timestamp."""
    data = pd.DataFrame({"score": p, "ret": y_ret}, index=times).dropna()
    groups = data.groupby(level=0)["score"]
    size = groups.transform("size")
    k = (size // 10).clip(lower=1)
    distinct = groups.transform("max") != groups.transform("min")
    high = groups.rank(method="average", ascending=False) <= k
    low = groups.rank(method="average") <= k
    top = data.loc[high & distinct, "ret"].groupby(level=0).mean()
    bottom = data.loc[low & distinct, "ret"].groupby(level=0).mean()
    top_mean = float(top.mean()) if not top.empty else 0.0
    bottom_mean = float(bottom.mean()) if not bottom.empty else 0.0
    return {
        "top_decile_net": top_mean - fee if not top.empty else 0.0,
        "bottom_decile_net": bottom_mean - fee if not bottom.empty else 0.0,
        "spread": top_mean - bottom_mean,
        "n_top_decile_bars": len(top),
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
    pack = build_alpha_panel_v4(
        tickers,
        data_dir,
        lookback_days=lookback_days,
        pt_atr=pt_atr,
        sl_atr=sl_atr,
        max_horizon=max_horizon,
        holdout_months=holdout_months,
    )
    return _fit_panel(
        pack, Path(out_dir), n_splits=n_splits, run_name=run_name, fee_rt=fee_rt,
        lgbm_params=lgbm_params,
    )


def _fit_panel(
    pack: dict[str, Any],
    out_dir: Path,
    *,
    n_splits: int,
    run_name: str,
    fee_rt: float,
    lgbm_params: dict[str, Any] | None,
) -> AlphaV2Result:
    set_run_context(run_name, stage="alpha_v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    X, y, ret = pack["X"], pack["y"], pack["ret"]
    hold = np.asarray(pack["in_holdout"], dtype=bool)
    feat_cols = list(pack["feat_cols"])

    train_idx = np.flatnonzero(pack["in_train"])
    if len(train_idx) < 5000:
        raise RuntimeError("not enough non-holdout rows")

    panel = pack["panel"]
    times = pd.DatetimeIndex(panel.index)
    label_end = pd.DatetimeIndex(panel["label_end"])
    folds = forward_label_folds(times[train_idx], label_end[train_idx], n_splits=n_splits)
    oof = np.full(len(train_idx), np.nan)
    fold_metrics: list[dict[str, Any]] = []

    for fi, (tr_rel, va_rel) in enumerate(folds):
        tr = train_idx[tr_rel]
        va = train_idx[va_rel]
        model, backend = _fit_lgbm_params(
            X[tr], y[tr], partition_weights(panel, tr), params=lgbm_params
        )
        p = _predict(model, backend, X[va])
        oof[va_rel] = p
        m = _clf_metrics(y[va], p)
        m.update(_decile_net(ret[va], p, times[va], fee_rt))
        m.update(
            fold=fi,
            validation_start=times[va].min().isoformat(),
            validation_end=times[va].max().isoformat(),
            train_label_end=label_end[tr].max().isoformat(),
        )
        fold_metrics.append(m)
        log.info(
            "fold=%s auc=%.3f top_decile_net=%.4f",
            fi,
            m["auc"],
            m["top_decile_net"],
        )

    model, backend = _fit_lgbm_params(
        X[train_idx], y[train_idx], partition_weights(panel, train_idx), params=lgbm_params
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

    metrics: dict[str, Any] = {
        **validation_metadata(times[train_idx], label_end[train_idx], pack["holdout_cut"]),
        "cv_folds": fold_metrics,
        "cv_auc_mean": float(np.mean([m["auc"] for m in fold_metrics])),
        "cv_top_decile_net_mean": float(np.mean([m["top_decile_net"] for m in fold_metrics])),
        "val": dict(fold_metrics[-1]),
        "backend": backend,
        **{
            key: pack["meta"][key]
            for key in ("feature_version", "pt_atr", "sl_atr", "max_horizon", "holdout_months")
        },
        "decile_metric": "same_bar_cross_sectional_label_return_proxy",
        "roundtrip_fee": fee_rt,
        "tickers": panel["ticker"].unique().tolist(),
        "n_features": len(feat_cols),
        "feat_cols": feat_cols,
    }
    if hold.any():
        p_ho = _cal(_predict(model, backend, X[hold]))
        metrics["holdout"] = {
            **_clf_metrics(y[hold], p_ho),
            **_decile_net(ret[hold], p_ho, times[hold], fee_rt),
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
