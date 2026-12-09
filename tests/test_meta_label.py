from __future__ import annotations

import numpy as np

from traider.alpha.meta_label import fit_meta_labeler, meta_size_multiplier


def test_meta_labeler_sizes_up_high_confidence():
    rng = np.random.default_rng(0)
    n = 800
    X = rng.normal(size=(n, 4))
    y = (X[:, 0] > 0).astype(int)
    side = np.ones(n)
    model = fit_meta_labeler(X, y, side)
    p = model.predict_proba(X, side=side)[:, 1]
    mult = meta_size_multiplier(p, enter_th=0.55)
    assert mult.shape == (n,)
    assert float(mult[p.argmax()]) > float(mult[p.argmin()])
    assert np.all((mult >= 0.0) & (mult <= 1.0))
