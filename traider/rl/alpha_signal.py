"""Per-ticker supervised signal used as an extra RL observation channel.

Every bar's score comes from a model fit only on labels that were fully
observed before that bar (walk-forward, purged by the label horizon):

* train bars  -> expanding-window out-of-fold scores (no in-sample scores,
  so the RL agent sees the same signal quality in training as in val/test);
* later bars  -> one model fit on the whole (purged) train window.

Bars with no usable history get the neutral score 0.5.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from traider.features.v4 import FEATURE_COLS
from traider.labels.triple_barrier import triple_barrier_labels

NEUTRAL_SCORE = 0.5
MIN_FIT_SAMPLES = 200


def _up_hit_labels(close: np.ndarray, horizon: int) -> np.ndarray:
    """1 = profit barrier hit first, 0 = stop barrier hit first, NaN = timeout."""
    lab = triple_barrier_labels(close, pt=0.02, sl=0.015, max_horizon=horizon)["label"]
    y = lab.to_numpy(dtype=np.float64)
    return np.where(y > 0, 1.0, np.where(y < 0, 0.0, np.nan))


def _fit_up_probability(X: np.ndarray, y: np.ndarray):
    """Fit a compact GBM; return a predict_proba(X)[:, 1] callable or None."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    y_int = y.astype(int)
    if X.shape[0] < MIN_FIT_SAMPLES or np.unique(y_int).size < 2:
        return None
    clf = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.06,
        max_iter=120,
        min_samples_leaf=80,
        early_stopping=False,  # avoid sklearn's random (non-chronological) val split
        random_state=42,
    )
    clf.fit(X, y_int)
    up_col = list(clf.classes_).index(1)
    return lambda X_new: clf.predict_proba(X_new)[:, up_col]


def fit_predict_alpha_score(
    frame: pd.DataFrame,
    train_df: pd.DataFrame,
    *,
    horizon: int = 12,
    n_folds: int = 4,
) -> np.ndarray:
    """Causal alpha score in [0, 1], one value per row of ``frame``.

    ``train_df`` must be a contiguous prefix of ``frame``; its rows are scored
    out-of-fold and everything after it is scored by a model fit on train only.
    """
    X_all = frame.loc[:, list(FEATURE_COLS)].to_numpy(dtype=np.float64)
    y = _up_hit_labels(frame["close"].to_numpy(dtype=np.float64), horizon)
    n = len(frame)
    score = np.full(n, NEUTRAL_SCORE, dtype=np.float32)

    train_pos = frame.index.get_indexer(train_df.index)
    if train_pos.size == 0:
        return score
    if not np.array_equal(train_pos, np.arange(train_pos.size)):
        raise ValueError("RL alpha training rows must be a chronological prefix of the full frame")
    train_end = train_pos.size

    def _fit_before(cutoff: int):
        """Fit on labeled bars whose label window closes before ``cutoff``."""
        pos = np.arange(0, max(0, cutoff - horizon))
        pos = pos[np.isfinite(y[pos])]
        return _fit_up_probability(X_all[pos], y[pos])

    # Out-of-fold scores inside the train window (first fold stays neutral).
    edges = np.linspace(0, train_end, max(2, n_folds) + 1).astype(int)
    for lo, hi in zip(edges[1:-1], edges[2:]):
        predict = _fit_before(int(lo))
        if predict is not None:
            score[lo:hi] = predict(X_all[lo:hi])

    # Everything after train (val / test) from the model fit on all of train.
    if train_end < n:
        predict = _fit_before(train_end)
        if predict is not None:
            score[train_end:] = predict(X_all[train_end:])
    return score
