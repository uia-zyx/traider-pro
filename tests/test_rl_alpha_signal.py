"""Alpha signal is walk-forward: no bar is scored by a model that saw its future."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from traider.features.v4 import FEATURE_COLS
from traider.rl.alpha_signal import NEUTRAL_SCORE, fit_predict_alpha_score


def _frame(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.012, size=n)))  # barriers get hit
    data = {c: rng.normal(size=n) for c in FEATURE_COLS}
    data.update(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": rng.uniform(1e5, 1e6, size=n),
        }
    )
    return pd.DataFrame(data, index=idx)


def test_fit_predict_alpha_score_shape():
    frame = _frame(400)
    score = fit_predict_alpha_score(frame, frame.iloc[:300], horizon=8)
    assert score.shape == (400,)
    assert np.isfinite(score).all()
    assert score.min() >= -0.01
    assert score.max() <= 1.01


def test_first_train_fold_is_neutral_and_later_bars_are_scored():
    n, n_train = 3000, 2000
    frame = _frame(n)
    score = fit_predict_alpha_score(frame, frame.iloc[:n_train], horizon=12, n_folds=4)
    first_fold = n_train // 4
    assert np.all(score[:first_fold] == NEUTRAL_SCORE)
    assert np.unique(score[n_train:]).size > 1  # val/test bars carry real scores


def test_scores_never_depend_on_future_data():
    """Rewriting every bar after t0 must not change scores up to t0."""
    n, n_train, t0 = 3000, 2000, 1500
    frame = _frame(n, seed=1)
    base = fit_predict_alpha_score(frame, frame.iloc[:n_train], horizon=12)

    changed = frame.copy()
    other = _frame(n, seed=99)
    changed.iloc[t0:] = other.iloc[t0:].to_numpy()
    shifted = fit_predict_alpha_score(changed, changed.iloc[:n_train], horizon=12)

    # Labels of bars < t0 - horizon look ahead at most `horizon` bars, so scores
    # strictly before t0 are only allowed to differ where a model fit on bars
    # >= t0 - horizon scored them. None of the out-of-fold models do.
    np.testing.assert_allclose(base[:t0], shifted[:t0], rtol=0, atol=1e-7)


def test_short_history_falls_back_to_neutral():
    frame = _frame(150)
    score = fit_predict_alpha_score(frame, frame.iloc[:100], horizon=8)
    assert np.all(score == NEUTRAL_SCORE)
