"""Optuna search for LightGBM — objective = purged-CV top-decile net return."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from traider.alpha.cv import purged_kfold_indices, purged_kfold_time_indices
from traider.alpha.panel_v4 import build_alpha_panel_v4
from traider.alpha.train_v2 import (
    AlphaV2Result,
    _clf_metrics,
    _decile_net,
    _fit_lgbm_params,
    _predict,
    train_alpha_v2,
)
from traider.logutil import get_logger, set_run_context

log = get_logger("traider.alpha.optuna")


def _cv_top_decile(
    X,
    y,
    w,
    ret,
    train_idx,
    *,
    max_horizon: int,
    n_splits: int,
    params: dict,
    fee_rt: float,
    train_times: np.ndarray | None = None,
) -> float:
    if train_times is not None and len(train_times) == len(train_idx):
        try:
            folds = purged_kfold_time_indices(
                train_times, n_splits=n_splits, embargo_bars=max_horizon
            )
        except ValueError:
            folds = purged_kfold_indices(
                len(train_idx), n_splits=n_splits, embargo=max_horizon
            )
    else:
        folds = purged_kfold_indices(len(train_idx), n_splits=n_splits, embargo=max_horizon)
    scores = []
    for tr_rel, va_rel in folds:
        tr, va = train_idx[tr_rel], train_idx[va_rel]
        model, backend = _fit_lgbm_params(
            X[tr], y[tr], w[tr], X[va], y[va], w[va], params=params
        )
        p = _predict(model, backend, X[va])
        scores.append(_decile_net(ret[va], p, fee=fee_rt)["top_decile_net"])
    return float(np.mean(scores)) if scores else -1.0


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
    X, y, w, ret = pack["X"], pack["y"], pack["w"], pack["ret"]
    hold = np.asarray(pack["in_holdout"], dtype=bool)
    train_idx = np.where(~hold)[0]
    train_times = np.asarray(pack["panel"].index[train_idx])
    storage = f"sqlite:///{(out_dir / 'optuna_lgbm.db').as_posix()}"
    study = optuna.create_study(
        study_name=run_name,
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
        score = _cv_top_decile(
            X,
            y,
            w,
            ret,
            train_idx,
            max_horizon=max_horizon,
            n_splits=n_splits,
            params=params,
            fee_rt=fee_rt,
            train_times=train_times,
        )
        log.info("trial=%s score=%.6f params=%s", trial.number, score, params)
        return score

    study.optimize(objective, n_trials=int(n_trials), show_progress_bar=False)
    best = dict(study.best_params)
    log.info("best_trial=%s value=%.6f", study.best_trial.number, study.best_value)

    # Final train with best hyperparams baked into train_alpha_v2 via env/defaults
    result: AlphaV2Result = train_alpha_v2(
        tickers,
        data_dir,
        out_dir,
        lookback_days=lookback_days,
        pt_atr=pt_atr,
        sl_atr=sl_atr,
        max_horizon=max_horizon,
        holdout_months=holdout_months,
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
        "n_trials": n_trials,
        "model_path": result.model_path,
        "metrics": result.metrics,
    }
    (out_dir / f"{run_name}_optuna.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return out
