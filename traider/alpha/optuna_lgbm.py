"""Optuna search for stable forward-CV top-decile net returns."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.alpha.cv import forward_label_folds
from traider.alpha.panel_v4 import build_alpha_panel_v4, partition_weights
from traider.alpha.train_v2 import (
    AlphaV2Result,
    _decile_net,
    _fit_lgbm_params,
    _fit_panel,
    _predict,
)
from traider.logutil import get_logger, set_run_context

log = get_logger("traider.alpha.optuna")


def _cv_top_decile(X, y, ret, times, folds, *, params: dict, fee_rt: float) -> float:
    scores = []
    for tr, va, weights in folds:
        model, backend = _fit_lgbm_params(X[tr], y[tr], weights, params=params)
        if backend != "lightgbm":
            raise RuntimeError("Optuna LightGBM search requires the LightGBM backend")
        p = _predict(model, backend, X[va])
        scores.append(_decile_net(ret[va], p, times[va], fee_rt)["top_decile_net"])
    return float(np.mean(scores) - np.std(scores))


def run_optuna_lgbm(
    tickers: list[str],
    data_dir: str | Path,
    out_dir: str | Path,
    *,
    n_trials: int = 40,
    lookback_days: int = 900,
    pt_atr: float = 2.0,
    sl_atr: float = 1.0,
    max_horizon: int = 54,
    holdout_months: int = 6,
    n_splits: int = 5,
    fee_rt: float = 0.0006,
    run_name: str = "alpha_v2_optuna",
) -> dict[str, Any]:
    try:
        import optuna
        from optuna.samplers import TPESampler
    except ImportError as e:
        raise RuntimeError("optuna required: uv pip install optuna") from e

    set_run_context(run_name, stage="optuna_lgbm")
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
    X, y, ret = pack["X"], pack["y"], pack["ret"]
    panel = pack["panel"]
    times = pd.DatetimeIndex(panel.index)
    ends = pd.DatetimeIndex(panel["label_end"])
    train_idx = np.flatnonzero(pack["in_train"])
    if len(train_idx) < 5000:
        raise RuntimeError("not enough non-holdout rows")
    partitions = forward_label_folds(times[train_idx], ends[train_idx], n_splits=n_splits)
    folds = []
    for tr_rel, va_rel in partitions:
        tr, va = train_idx[tr_rel], train_idx[va_rel]
        folds.append((tr, va, partition_weights(panel, tr)))
    signature = hashlib.sha256(f"forward-decile-v1:{fee_rt}:{n_splits}:{pack['feat_cols']}".encode())
    for values in (
        X, y, ret, times.asi8, ends.asi8, panel["bar_id"].to_numpy(), panel["bars_held"].to_numpy()
    ):
        signature.update(np.ascontiguousarray(values[train_idx]).tobytes())
    study_name = f"{run_name}:{signature.hexdigest()[:16]}"
    storage = f"sqlite:///{(out_dir / 'optuna_lgbm.db').as_posix()}"
    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=TPESampler(seed=42),
        storage=storage,
        load_if_exists=True,
    )

    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 50, 500),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-2, 10.0, log=True),
            "num_boost_round": trial.suggest_int("num_boost_round", 100, 600),
        }
        score = _cv_top_decile(X, y, ret, times, folds, params=params, fee_rt=fee_rt)
        log.info("trial=%s score=%.6f params=%s", trial.number, score, params)
        return score

    study.optimize(objective, n_trials=int(n_trials), show_progress_bar=False)
    best = dict(study.best_params)
    log.info("best_trial=%s value=%.6f", study.best_trial.number, study.best_value)

    result: AlphaV2Result = _fit_panel(
        pack,
        out_dir,
        n_splits=n_splits,
        run_name=run_name,
        fee_rt=fee_rt,
        lgbm_params=best,
    )
    out = {
        "ok": True,
        "best_value": float(study.best_value),
        "best_params": best,
        "best_trial": study.best_trial.number,
        "study_name": study_name,
        "objective": "mean_forward_top_decile_net_minus_fold_std",
        "n_trials": n_trials,
        "model_path": result.model_path,
        "metrics": result.metrics,
    }
    (out_dir / f"{run_name}_optuna.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return out
