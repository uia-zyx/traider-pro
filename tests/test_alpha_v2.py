from __future__ import annotations

import numpy as np
import pandas as pd

from traider.alpha.cv import (
    forward_label_folds,
    holdout_label_split,
    purged_kfold_indices,
    purged_kfold_time_indices,
)
from traider.alpha.rank_labels import rank_labels
from traider.labels.triple_barrier import atr_barrier_labels, triple_barrier_labels


def test_purged_kfold_no_overlap_with_embargo():
    folds = purged_kfold_indices(10_000, n_splits=5, embargo=54)
    assert len(folds) >= 2
    for tr, va in folds:
        assert len(np.intersect1d(tr, va)) == 0
        # train must not include embargo after val end
        assert tr.max() < 10_000


def test_purged_kfold_time_embargo_spans_all_tickers_at_timestamp():
    """Embargo must be measured in unique timestamps, not panel row count.

    With 17 rows per bar, row-based embargo=54 only covers ~3 bars. Time-based
    embargo=54 must drop every row whose timestamp falls inside that window.
    """
    n_times = 500
    n_tickers = 17
    times = np.repeat(pd.date_range("2024-01-01", periods=n_times, freq="10min"), n_tickers)
    folds = purged_kfold_time_indices(times, n_splits=5, embargo_bars=54)
    assert len(folds) >= 2
    uniq = pd.DatetimeIndex(times).unique().sort_values()
    time_to_ord = {t: i for i, t in enumerate(uniq)}
    ords = np.array([time_to_ord[pd.Timestamp(t)] for t in times], dtype=int)
    for tr, va in folds:
        assert len(np.intersect1d(tr, va)) == 0
        va_ords = ords[va]
        lo, hi = int(va_ords.min()), int(va_ords.max())
        banned = (ords >= lo - 54) & (ords <= hi + 54)
        assert not np.any(banned[tr]), "train leaked into time-embargo around val"


def test_atr_barrier_runs():
    rng = np.random.default_rng(0)
    px = 100 + np.cumsum(rng.normal(0, 0.3, size=500))
    atr = np.full(500, 1.0)
    lab = atr_barrier_labels(px, atr, pt_atr=2.0, sl_atr=1.0, max_horizon=30)
    assert set(np.unique(lab["label"])).issubset({-1, 0, 1})
    assert len(lab) == 500


def test_pct_barrier_profit():
    px = np.array([100.0] * 10 + [106.0] * 5)
    lab = triple_barrier_labels(px, pt=0.05, sl=0.02, max_horizon=20)
    assert int(lab["label"].iloc[0]) == 1


def test_forward_folds_and_frozen_holdout_purge_sparse_label_ends():
    bars = pd.date_range("2025-01-01", periods=360, freq="10min")
    times = bars.repeat(3)
    ends = times + pd.to_timedelta(np.tile([30, 70, 230], len(bars)), unit="min")
    cut = bars[293]
    train, holdout = holdout_label_split(times, ends, cut)
    assert not train[times >= cut].any()
    assert not train[ends >= cut].any()
    assert not holdout[times < cut].any()
    assert (~(train | holdout)).any()
    folds = forward_label_folds(times[train], ends[train], n_splits=4)
    for training, validation in folds:
        assert ends[train][training].max() < times[train][validation].min()


def test_residual_rank_waits_for_slowest_ticker_label():
    starts = pd.DatetimeIndex(["2025-01-02 15:00"] * 3)
    ends = pd.to_datetime(["2025-01-02 15:10", "2025-01-02 15:40", "2025-01-03 10:00"])
    panel = pd.DataFrame({"fwd_ret_2": [0.02, 0.01, -0.02], "fwd_end_2": ends}, index=starts)
    _, ranks, label_end = rank_labels(panel, 2)
    np.testing.assert_allclose(ranks, [1.0, 2 / 3, 1 / 3])
    assert (label_end == ends[-1]).all()
