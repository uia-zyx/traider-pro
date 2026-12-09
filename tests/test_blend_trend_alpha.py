from __future__ import annotations

import numpy as np
import pytest

from scripts.run_blend_wf import _windows
from traider.alpha.blend_trend_alpha import equal_risk_blend_rets


def test_equal_risk_blend_improves_diversification():
    rng = np.random.default_rng(0)
    a = rng.normal(0.01, 0.05, size=40)
    t = rng.normal(0.008, 0.08, size=40)
    out = equal_risk_blend_rets(a.tolist(), t.tolist())
    assert out["n"] == 40
    assert abs(out["w_alpha"] + out["w_trend"] - 1.0) < 1e-9
    assert out["w_alpha"] > out["w_trend"]  # lower-vol sleeve gets more weight


def test_blend_weights_ignore_current_and_future_returns():
    alpha = [0.01, -0.02, 0.03, 0.05, 0.06]
    trend = [0.03, -0.09, 0.12, -0.2, 0.15]
    original = equal_risk_blend_rets(alpha, trend)
    edited = equal_risk_blend_rets([*alpha[:3], 0.5, 0.6], [*trend[:3], 0.0, 0.0])
    assert original["alpha_weights"][:3] == [0.5, 0.5, 0.5]
    assert original["alpha_weights"][:4] == edited["alpha_weights"][:4]
    assert original["rets"][:3] == edited["rets"][:3]
    assert original["alpha_weights"][3] != 0.5


def test_blend_requires_verified_equal_length_non_overlapping_periods():
    report = {
        "protocol": {"version": "nested_label_end_v1"},
        "params": {"test_months": 3},
        "folds": [
            {"ret": 0.001, "test_start": "2025-01-01", "test_end": "2025-04-01"},
            {"ret": -0.012, "test_start": "2025-04-01", "test_end": "2025-07-01"},
        ],
    }
    windows, period_months = _windows(report)
    assert len(windows) == 2 and period_months == 3
    with pytest.raises(ValueError, match="current nested"):
        _windows({**report, "protocol": {}})
    report["folds"][1] = {
        "ret": -0.012, "test_start": "2025-03-01", "test_end": "2025-06-01",
    }
    with pytest.raises(ValueError, match="nonoverlapping"):
        _windows(report)
