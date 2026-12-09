from __future__ import annotations

import numpy as np
import pytest

from traider.broker.sim import SimBroker


def test_participation_caps_buy():
    br = SimBroker(1, fee_rate=0.0, slippage=0.0, max_bar_participation=0.10)
    br.reset(100_000.0)
    # Want 100% in asset @100 → 1000 shares, but bar vol=500 → cap 50
    out = br.rebalance_to_weights(
        np.array([1.0]),
        np.array([100.0]),
        bar_volumes=np.array([500.0]),
    )
    assert out.shares[0] == 50.0
    assert out.n_orders == 1


def test_zero_volume_blocks_trade():
    br = SimBroker(1, fee_rate=0.0, slippage=0.0, max_bar_participation=0.10)
    br.reset(100_000.0)
    out = br.rebalance_to_weights(
        np.array([1.0]),
        np.array([100.0]),
        bar_volumes=np.array([0.0]),
    )
    assert out.shares[0] == 0.0
    assert out.n_orders == 0


def test_spread_makes_buy_dearer_than_mid():
    br = SimBroker(
        1, fee_rate=0.0, slippage=0.0, spreads=np.array([0.02]), max_bar_participation=1.0
    )
    br.reset(10_000.0)
    mid = 100.0
    out = br.rebalance_to_weights(np.array([1.0]), np.array([mid]), bar_volumes=None)
    # paid mid*(1+0.01) = 101 per share; cash drop > mid * shares
    assert out.shares[0] > 0
    assert br.cash < 10_000.0 - out.shares[0] * mid + 1e-6


def test_overnight_financing_charges_borrowed_cash_and_short_notional():
    """Long on margin (cash < 0) and shorts pay overnight rates."""
    br = SimBroker(
        1,
        fee_rate=0.0,
        slippage=0.0,
        max_bar_participation=1.0,
        margin_mode="bcs_discount",
        discounts=np.array([0.5]),
        margin_budget=1.0,
        overnight_borrow_rate=0.20,  # 20% / year on negative cash
        overnight_short_rate=0.10,  # 10% / year on short notional
    )
    br.reset(100_000.0)
    # Target weight 2.0 @ 100 → need ~200k notional → cash goes negative
    br.rebalance_to_weights(np.array([2.0]), np.array([100.0]), bar_volumes=None)
    assert br.cash < 0.0
    cash_before = br.cash
    eq_before = br.equity(np.array([100.0]))
    paid = br.apply_overnight(np.array([100.0]), days=1.0)
    assert paid > 0.0
    assert br.cash == pytest.approx(cash_before - paid)
    assert br.equity(np.array([100.0])) < eq_before


def test_dividend_debit_on_short_and_credit_on_long():
    br = SimBroker(2, fee_rate=0.0, slippage=0.0, max_bar_participation=1.0)
    br.reset(100_000.0)
    # Long asset 0, short asset 1
    br.rebalance_to_weights(
        np.array([0.5, -0.5]),
        np.array([100.0, 100.0]),
        bar_volumes=None,
    )
    shares = br.shares.copy()
    assert shares[0] > 0 and shares[1] < 0
    cash_before = br.cash
    div = np.array([2.0, 2.0])  # 2 currency units per share
    net = br.apply_dividends(div)
    # long receives +2*shares0, short pays -2*|shares1|
    expected = float(shares[0] * 2.0 + shares[1] * 2.0)
    assert net == pytest.approx(expected)
    assert br.cash == pytest.approx(cash_before + expected)
