from __future__ import annotations

import numpy as np

from traider.broker.sim import SimBroker
from traider.portfolio.engine import PortfolioEngine
from traider.portfolio.leverage_mc import suggest_leverage


def test_engine_emits_short_weights():
    eng = PortfolioEngine(
        enter_th=0.55,
        exit_th=0.5,
        allow_short=True,
        topk_long=2,
        topk_short=1,
        leverage=1.0,
        fee_rate=0.0,
        min_edge=0.0,
    )
    proba = np.array([0.9, 0.1, 0.5], dtype=np.float64)
    atr = np.array([0.01, 0.01, 0.01], dtype=np.float64)
    w = eng.weights_from_scores(
        proba,
        atr,
        breadth_pos=0.6,
        median_short=0.0,
        max_rvol=1.0,
        mean_htf=0.2,
        mean_adx=0.25,
    )
    assert w[0] > 0
    assert w[1] < 0
    assert abs(w).sum() <= 1.0 + 1e-9


def test_engine_topk_long_only():
    eng = PortfolioEngine(
        enter_th=0.55,
        exit_th=0.5,
        allow_short=False,
        topk_long=1,
        min_edge=0.0,
        fee_rate=0.0,
    )
    proba = np.array([0.9, 0.8, 0.7], dtype=np.float64)
    atr = np.full(3, 0.01)
    w = eng.weights_from_scores(
        proba,
        atr,
        breadth_pos=0.6,
        median_short=0.0,
        max_rvol=1.0,
        mean_htf=0.2,
        mean_adx=0.25,
    )
    assert (w > 0).sum() == 1
    assert w[0] > 0


def test_simbroker_holds_negative_shares():
    br = SimBroker(2, fee_rate=0.0, slippage=0.0, max_bar_participation=1.0)
    br.reset(100_000.0)
    res = br.rebalance_to_weights(
        np.array([0.4, -0.3], dtype=np.float64),
        np.array([100.0, 50.0], dtype=np.float64),
        bar_volumes=np.array([1e9, 1e9], dtype=np.float64),
    )
    assert res.n_orders >= 1
    assert br._shares[1] < 0


def test_leverage_mc_finite():
    rng = np.random.default_rng(0)
    rets = rng.normal(0.002, 0.01, size=80)
    out = suggest_leverage(rets, n_paths=500, max_leverage=3.0)
    assert 0.5 <= out["leverage"] <= 3.0
    assert np.isfinite(out["p_dd50"])
