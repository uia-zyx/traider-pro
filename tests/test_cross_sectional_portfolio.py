from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from traider.models.cross_sectional.portfolio import PortfolioConfig, simulate_portfolio


def _config(**overrides) -> PortfolioConfig:
    return PortfolioConfig(**{
        "initial_capital": 100.0,
        "top_k": 1,
        "max_weight": 1.0,
        "fee_bps": 0.0,
        "slippage_bps": 0.0,
        "reserve_exit_cost": False,
        **overrides,
    })


def test_next_open_trade_marks_existing_holdings_through_gap():
    dates = pd.bdate_range("2025-01-02", periods=3)
    scores = np.array([[0.9, 0.1], [0.1, 0.9], [0.9, 0.1]])
    prices = np.array([[100.0, 100.0], [200.0, 100.0], [100.0, 100.0]])
    result = simulate_portfolio(scores, prices, prices, dates, config=_config())
    np.testing.assert_allclose(result.equity, [100.0, 100.0, 50.0])
    np.testing.assert_allclose(result.weights, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert result.n_orders == 3
    assert result.to_metrics()["max_dd"] == pytest.approx(-0.5)


def test_full_investment_pays_costs_without_borrowing():
    dates = pd.bdate_range("2025-01-02", periods=2)
    scores = np.ones((2, 1))
    prices = np.full((2, 1), 100.0)
    result = simulate_portfolio(
        scores, prices, prices, dates,
        config=_config(fee_bps=200.0, slippage_bps=100.0, reserve_exit_cost=True),
    )
    allocated = 100.0 / (1.01 * 1.02)
    assert result.cash[-1] == pytest.approx(0.0, abs=1e-10)
    assert result.weights[-1, 0] == pytest.approx(1.0)
    assert result.fees_paid == pytest.approx(allocated * 0.02 * 1.01)
    assert result.slippage_paid == pytest.approx(allocated * 0.01)
    assert result.estimated_exit_cost == pytest.approx(allocated * (0.01 + 0.02 * 0.99))
    assert result.equity[-1] == pytest.approx(allocated - result.estimated_exit_cost)


def test_drawdown_includes_open_mark_even_when_close_recovers():
    dates = pd.bdate_range("2025-01-02", periods=3)
    closes = np.full((3, 1), 100.0)
    opens = closes.copy()
    opens[-1, 0] = 60.0
    result = simulate_portfolio(
        np.ones_like(closes), opens, closes, dates, config=_config(rebalance_every=10_000),
    )
    np.testing.assert_allclose(result.equity, [100.0, 100.0, 100.0])
    assert result.to_metrics()["max_dd"] == pytest.approx(-0.4)
    assert result.to_metrics()["sharpe"] == 0.0


def test_missing_selected_open_leaves_cash_without_changing_asset_choice():
    dates = pd.bdate_range("2025-01-02", periods=2)
    scores = np.array([[0.9, 0.1], [0.1, 0.9]])
    prices = np.array([[100.0, 100.0], [np.nan, 100.0]])
    result = simulate_portfolio(
        scores, prices, prices, dates, config=_config(), tickers=["A", "B"],
    )
    assert result.cash[-1] == 100.0
    assert result.n_orders == 0
    assert result.unfilled_orders == 1
    assert result.unfilled_openings == (("2025-01-03", "A"),)


def test_breadth_filter_uses_signal_day_observation():
    dates = pd.bdate_range("2025-01-02", periods=3)
    prices = np.full((3, 1), 100.0)
    result = simulate_portfolio(
        np.ones_like(prices), prices, prices, dates,
        config=_config(min_market_breadth=0.0),
        market_breadth=np.array([-1.0, 1.0, -1.0]),
    )
    np.testing.assert_allclose(result.cash, [100.0, 100.0, 0.0])
    assert result.market_filtered_signals == 1


def test_halt_reserves_exposure_and_resumed_sale_uses_the_real_open():
    dates = pd.bdate_range("2025-01-02", periods=4)
    scores = np.array([[0.9, 0.1], [0.1, 0.9], [0.1, 0.9], [0.1, 0.9]])
    prices = np.array([[100.0, 100.0], [100.0, 100.0], [np.nan, 100.0], [50.0, 100.0]])
    with pytest.raises(ValueError, match=r"missing opening price for held asset\(s\) A"):
        simulate_portfolio(scores, prices, prices, dates, config=_config(), tickers=["A", "B"])

    result = simulate_portfolio(
        scores, prices, prices, dates,
        config=_config(carry_halts=True, max_weight=0.4, max_exposure=0.6),
        tickers=["A", "B"],
    )
    np.testing.assert_allclose(result.equity, [100.0, 100.0, 100.0, 80.0])
    np.testing.assert_allclose(result.weights[2], [0.4, 0.2])
    np.testing.assert_allclose(result.weights[3], [0.0, 0.4])
    assert result.stale_open_marks == 1
    assert result.stale_close_marks == 1
    assert result.blocked_sales == result.unfilled_orders == 1
    assert result.blocked_sale_openings == (("2025-01-06", "A"),)
