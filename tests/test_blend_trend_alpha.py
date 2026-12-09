from __future__ import annotations

import numpy as np

from traider.alpha.blend_trend_alpha import equal_risk_blend_rets


def test_equal_risk_blend_improves_diversification():
    rng = np.random.default_rng(0)
    a = rng.normal(0.01, 0.05, size=40)
    t = rng.normal(0.008, 0.08, size=40)
    out = equal_risk_blend_rets(a.tolist(), t.tolist())
    assert out["n"] == 40
    assert abs(out["w_alpha"] + out["w_trend"] - 1.0) < 1e-9
    assert out["w_alpha"] > out["w_trend"]  # lower-vol sleeve gets more weight
