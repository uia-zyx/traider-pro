from __future__ import annotations

import pytest

from traider.broker.virtual import VirtualPortfolio


def test_buy_sell_and_equity():
    vp = VirtualPortfolio()
    vp.reset(100_000)
    buy = vp.place(ticker="SBER", side="buy", quantity=10, price=250.0)
    assert buy["side"] == "buy"
    assert vp.shares["SBER"] == 10
    assert vp.cash < 100_000

    prices = {"SBER": 260.0}
    eq = vp.equity(prices)
    assert eq == pytest.approx(vp.cash + 10 * 260.0)

    sell = vp.place(ticker="SBER", side="sell", quantity=10, price=260.0)
    assert sell["side"] == "sell"
    assert "SBER" not in vp.shares
    summary = vp.summary({"SBER": 260.0})
    assert summary["positions_count"] == 0
    assert summary["equity_rub"] == pytest.approx(vp.cash)


def test_insufficient_cash():
    vp = VirtualPortfolio()
    vp.reset(1000)
    with pytest.raises(ValueError, match="маржи|кэша"):
        vp.place(ticker="SBER", side="buy", quantity=100, price=250.0)


def test_leverage_equity_stable_on_buy_sell():
    vp = VirtualPortfolio()
    vp.reset(1_000_000)
    vp.place(ticker="SBER", side="buy", quantity=100, price=100.0, leverage=2.0)
    eq_buy = vp.equity({"SBER": 100.0})
    buy_fee = 100 * 100 * vp.fee_rate
    assert eq_buy == pytest.approx(1_000_000 - buy_fee, abs=1.0)
    assert vp.debt["SBER"] == pytest.approx(5_000.0)
    # капитал уже полный после покупки (кэш+mtm−долг), не «оживает» только на продаже
    assert eq_buy > 999_000
    vp.place(ticker="SBER", side="sell", quantity=100, price=100.0)
    assert not vp.debt
    sell_fee = 100 * 100 * vp.fee_rate
    assert vp.equity({}) == pytest.approx(eq_buy - sell_fee, abs=1.0)


def test_leverage_partial_sell_repays_proportional_debt():
    vp = VirtualPortfolio()
    vp.reset(1_000_000)
    vp.place(ticker="SBER", side="buy", quantity=100, price=100.0, leverage=2.0)
    assert vp.debt["SBER"] == pytest.approx(5_000.0)
    vp.place(ticker="SBER", side="sell", quantity=50, price=100.0)
    assert vp.shares["SBER"] == pytest.approx(50.0)
    assert vp.debt["SBER"] == pytest.approx(2_500.0)
    eq = vp.equity({"SBER": 100.0})
    assert eq == pytest.approx(1_000_000 - 100 * 100 * vp.fee_rate - 50 * 100 * vp.fee_rate, abs=2.0)
