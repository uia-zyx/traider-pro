from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from traider.research.lib_allocators import (
    alloc_equal,
    alloc_inv_vol,
    alloc_min_var,
    alloc_risk_parity,
)
from traider.research.lib_signals import signal_pca_resid, signal_ridge_forecast, signal_roc


def _frames(n: int = 121) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(42)
    index = pd.date_range("2025-01-01", periods=n, freq="10min")
    return {
        ticker: pd.DataFrame({"close": 100.0 * np.exp(rng.normal(0.0, 0.02, n).cumsum())}, index=index)
        for ticker in ("A", "B", "C")
    }


def test_signal_before_first_common_observation_stays_neutral():
    frames = _frames(8)
    frames["B"] = frames["B"].iloc[3:]
    # A's native order must not affect how earlier scores are filled.
    frames["A"] = frames["A"].iloc[::-1]
    result = signal_roc(frames, list(frames), win=1)
    original_order = pd.Series(result["A"], index=frames["A"].index).sort_index()
    np.testing.assert_array_equal(original_order.iloc[:4], np.full(4, 0.5))
    assert np.any(original_order.iloc[4:] != 0.5)


def test_tied_roc_keeps_equal_scores_and_single_valid_signal_is_neutral():
    idx = pd.date_range("2025-01-01", periods=3, freq="10min")
    frames = {
        ticker: pd.DataFrame({"close": close}, index=idx)
        for ticker, close in {
            "A": [1.0, 2.0, 4.0],
            "B": [np.nan, 2.0, 4.0],
            "C": [np.nan, 2.0, 1.0],
        }.items()
    }
    result = signal_roc(frames, list(frames), win=1)
    np.testing.assert_array_equal([row[1] for row in result.values()], np.full(3, 0.5))
    assert result["A"][2] == result["B"][2] > result["C"][2]


@pytest.mark.parametrize("signal, options", [
    (signal_pca_resid, {"win": 20}),
    (signal_ridge_forecast, {"lookbacks": (1, 5), "refit_every": 20}),
])
def test_extending_history_does_not_change_previous_scores(signal, options):
    frames = _frames()
    prefix = {ticker: frame.iloc[:114] for ticker, frame in frames.items()}
    old = signal(prefix, list(frames), **options)
    extended = signal(frames, list(frames), **options)
    for ticker, score in old.items():
        np.testing.assert_array_equal(score, extended[ticker][:len(score)])
    assert any(np.any(np.abs(score - 0.5) > 1e-10) for score in old.values())


@pytest.mark.parametrize("allocator", (alloc_inv_vol, alloc_min_var, alloc_risk_parity))
def test_weights_respect_cap_and_keep_score_direction(allocator):
    rng = np.random.default_rng(5)
    returns = rng.normal(size=(80, 3)) * [0.01, 0.05, 0.1]
    weights = allocator(np.array([0.1, 0.5, 0.9]), returns, k=1, max_w=0.15)
    assert -0.15 <= weights[0] < 0
    assert weights[1] == 0
    assert 0 < weights[2] <= 0.15
    assert np.abs(weights).sum() <= 0.30


def test_equal_allocator_leaves_cash_and_skips_tied_or_missing_names():
    np.testing.assert_array_equal(alloc_equal(np.array([0.0, 1.0]), max_w=0.2), [-0.2, 0.2])
    np.testing.assert_array_equal(alloc_equal(np.array([0.5, 0.5, 0.5])), np.zeros(3))
    np.testing.assert_array_equal(alloc_equal(np.array([0.5, np.nan])), np.zeros(2))
    np.testing.assert_array_equal(alloc_equal(np.array([0.1, 0.1, 0.9]), k=1), [0, 0, 0.25])
