"""PortfolioEngine meta-label sizing + z_sigma path."""
from __future__ import annotations

import numpy as np

from traider.portfolio.engine import PortfolioEngine


def test_meta_size_zeros_weak_trades_in_z_sigma():
    eng = PortfolioEngine(
        weight_mode="z_sigma",
        leverage=1.0,
        max_w=0.4,
        ignore_regime=True,
        use_meta_size=True,
        meta_enter_th=0.55,
        weight_eps=0.0,
    )
    scores = np.array([0.1, 0.2, 0.8, 0.9, 0.55])
    atr = np.full(5, 0.02)
    meta = np.array([0.9, 0.9, 0.1, 0.1, 0.9])  # kill high-score names
    w = eng.weights_from_scores(
        scores,
        atr,
        breadth_pos=0.5,
        median_short=0.0,
        max_rvol=1.0,
        mean_htf=0.0,
        mean_adx=0.25,
        meta_proba=meta,
    )
    # High alpha names with low meta proba should be near zero after sizing.
    assert abs(float(w[2])) < 1e-8
    assert abs(float(w[3])) < 1e-8
    assert abs(float(w.sum())) < 1e-8


def test_meta_size_off_ignores_proba():
    eng = PortfolioEngine(weight_mode="z_sigma", leverage=1.0, ignore_regime=True, use_meta_size=False)
    scores = np.array([0.1, 0.9, 0.5, 0.2, 0.8])
    atr = np.full(5, 0.02)
    w0 = eng.weights_from_scores(
        scores, atr, breadth_pos=0.5, median_short=0.0, max_rvol=1.0, mean_htf=0.0, mean_adx=0.2
    )
    w1 = eng.weights_from_scores(
        scores,
        atr,
        breadth_pos=0.5,
        median_short=0.0,
        max_rvol=1.0,
        mean_htf=0.0,
        mean_adx=0.2,
        meta_proba=np.zeros(5),
    )
    assert np.allclose(w0, w1)


def test_finrlx_weight_mode_runs():
    eng = PortfolioEngine(
        weight_mode="finrlx",
        use_meta_size=True,
        meta_enter_th=0.55,
        topk_long=2,
        topk_short=2,
        ignore_regime=True,
        leverage=1.0,
        max_w=0.3,
    )
    scores = np.array([0.15, 0.25, 0.55, 0.75, 0.9])
    atr = np.full(5, 0.02)
    meta = np.array([0.8, 0.8, 0.2, 0.7, 0.9])
    w = eng.weights_from_scores(
        scores,
        atr,
        breadth_pos=0.5,
        median_short=0.0,
        max_rvol=1.0,
        mean_htf=0.0,
        mean_adx=0.2,
        meta_proba=meta,
    )
    assert w.shape == (5,)
    assert np.isfinite(w).all()
