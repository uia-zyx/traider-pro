"""Market-neutral w ∝ z/σ allocator."""
from __future__ import annotations

import numpy as np

from traider.portfolio.neutral import weights_z_over_sigma


def test_weights_sum_to_zero_and_use_all_names():
    scores = np.array([0.1, 0.2, 0.8, 0.9, 0.55])
    vol = np.array([0.02, 0.02, 0.01, 0.01, 0.02])
    w = weights_z_over_sigma(scores, vol, gross=1.0, max_name=0.4)
    assert abs(float(w.sum())) < 1e-9
    assert abs(float(np.abs(w).sum()) - 1.0) < 1e-6
    assert np.all(np.abs(w) <= 0.4 + 1e-9)
    # High score / low vol should be long
    assert w[3] > 0 and w[0] < 0


def test_weights_handle_constant_scores():
    scores = np.full(6, 0.5)
    vol = np.full(6, 0.02)
    w = weights_z_over_sigma(scores, vol, gross=1.0)
    assert np.allclose(w, 0.0)
