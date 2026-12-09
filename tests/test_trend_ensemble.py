from __future__ import annotations

import numpy as np

from traider.rl.trend_ensemble import ensemble_signal, vol_target_weights


def test_ensemble_signal_in_unit_interval_and_causal():
    rng = np.random.default_rng(0)
    close = 100 + np.cumsum(rng.normal(0, 0.5, size=400))
    sig = ensemble_signal(close)
    assert sig.shape == close.shape
    assert np.all(np.isfinite(sig))
    assert np.all(sig >= -1.0) and np.all(sig <= 1.0)
    # First bar has no history → neutral
    assert float(sig[0]) == 0.0


def test_vol_target_weights_scale_inverse_to_vol():
    sig = np.array([1.0, 1.0, -1.0, -1.0])
    vol = np.array([0.01, 0.02, 0.01, 0.02])
    w = vol_target_weights(sig, vol, target_vol=0.01, gross=1.0)
    assert abs(w[0]) > abs(w[1])
    assert abs(float(np.abs(w).sum()) - 1.0) < 1e-6
