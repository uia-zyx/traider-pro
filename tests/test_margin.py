"""BCS discount / haircut margin vs gross leverage."""
from __future__ import annotations

import numpy as np

from traider.broker.sim import SimBroker
from traider.portfolio.engine import PortfolioEngine
from traider.portfolio.margin import (
    implied_leverage,
    margin_usage,
    normalize_discount,
    parse_discounts_payload,
    scale_weights_to_margin,
)


def test_normalize_and_implied():
    assert normalize_discount(0.25) == 0.25
    assert normalize_discount(None) == 1.0
    assert normalize_discount(0) == 1.0
    assert abs(implied_leverage(0.25) - 4.0) < 1e-9
    assert abs(implied_leverage(1.0) - 1.0) < 1e-9


def test_parse_discounts_payload():
    raw = [
        {"ticker": "SBER", "discountLong": 0.5},
        {"ticker": "gazp", "discountLong": 1.0},
    ]
    m = parse_discounts_payload(raw)
    assert m["SBER"] == 0.5
    assert m["GAZP"] == 1.0


def test_scale_weights_to_margin():
    w = np.array([2.0, 2.0])
    d = np.array([0.5, 0.5])
    out = scale_weights_to_margin(w, d, margin_budget=1.0)
    assert abs(margin_usage(out, d) - 1.0) < 1e-9
    assert abs(out[0] - 1.0) < 1e-9


def test_engine_bcs_discount_equal_weight():
    eng = PortfolioEngine(
        equal_weight=True,
        allow_short=False,
        topk_long=2,
        topk_short=0,
        margin_mode="bcs_discount",
        margin_budget=1.0,
        default_discount=0.25,
        max_w=10.0,
        ignore_regime=True,
        rank_mode=True,
        min_cs_pct=0.5,
    )
    n = 4
    proba = np.array([0.9, 0.8, 0.2, 0.1])
    atr = np.full(n, 0.01)
    d = np.full(n, 0.25)
    w = eng.weights_from_scores(
        proba,
        atr,
        breadth_pos=0.6,
        median_short=0.0,
        max_rvol=1.0,
        mean_htf=1.0,
        mean_adx=0.2,
        discounts=d,
    )
    assert margin_usage(w, d) <= 1.0 + 1e-9
    # With d=0.25, budget=1 → gross notional up to ~4
    assert float(np.abs(w).sum()) > 2.0


def test_engine_discount_one_no_leverage():
    eng = PortfolioEngine(
        equal_weight=True,
        allow_short=False,
        topk_long=1,
        topk_short=0,
        margin_mode="bcs_discount",
        margin_budget=1.0,
        default_discount=1.0,
        max_w=10.0,
        ignore_regime=True,
        rank_mode=True,
        min_cs_pct=0.5,
    )
    proba = np.array([0.95, 0.1, 0.1])
    atr = np.full(3, 0.01)
    d = np.ones(3)
    w = eng.weights_from_scores(
        proba,
        atr,
        breadth_pos=0.6,
        median_short=0.0,
        max_rvol=1.0,
        mean_htf=1.0,
        mean_adx=0.2,
        discounts=d,
    )
    assert abs(margin_usage(w, d) - float(np.abs(w).sum())) < 1e-9
    assert float(np.abs(w).sum()) <= 1.0 + 1e-9


def test_sim_broker_margin_allows_borrow():
    """При discount=0.25 брокер может держать >1× нотионала (cash < 0)."""
    n = 1
    d = np.array([0.25])
    br = SimBroker(
        n,
        fee_rate=0.0,
        slippage=0.0,
        margin_mode="bcs_discount",
        discounts=d,
        margin_budget=1.0,
        max_bar_participation=1.0,
    )
    br.reset(100_000.0)
    prices = np.array([100.0])
    res = br.rebalance_to_weights(np.array([4.0]), prices)
    assert res.n_orders >= 1
    assert float(np.abs(br.weights(prices)).sum()) > 2.0
    assert br.cash < 0  # заём под маржу
