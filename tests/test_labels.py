from __future__ import annotations

import numpy as np

from traider.labels.triple_barrier import triple_barrier_labels


def test_triple_barrier_hits_profit():
    # flat then +6% jump within horizon
    px = np.array([100.0] * 10 + [106.0] * 5, dtype=np.float64)
    lab = triple_barrier_labels(px, pt=0.05, sl=0.02, max_horizon=20)
    assert int(lab["label"].iloc[0]) == 1


def test_triple_barrier_hits_stop():
    px = np.array([100.0] * 5 + [97.0] * 10, dtype=np.float64)
    lab = triple_barrier_labels(px, pt=0.05, sl=0.02, max_horizon=20)
    assert int(lab["label"].iloc[0]) == -1


def test_holdout_cut():
    import pandas as pd

    from traider.data.holdout import holdout_cut_ts

    idx = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    cut = holdout_cut_ts(idx, 3)
    assert cut is not None
    assert cut.month >= 9
