from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from traider.portfolio.engine import PortfolioEngine, backtest_alpha_portfolio


def _frame(index: pd.DatetimeIndex, volumes: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"open": 100.0, "close": 100.0, "volume": volumes}, index=index)


def test_next_open_trade_does_not_use_next_bar_volume():
    index = pd.date_range("2024-01-05 10:00", periods=10, freq="10min")
    volumes = np.full(10, 100_000.0)
    volumes[0] = 0.0
    result = backtest_alpha_portfolio(
        {"A": _frame(index, volumes)},
        {"A": np.full(10, 0.9)},
        tickers=["A"],
        engine=PortfolioEngine(allow_short=False, equal_weight=True, ignore_regime=True, rank_mode=False),
    )
    assert result["n_trades"] == 0


def test_overnight_cost_charges_the_position_held_before_monday_open():
    friday = pd.date_range("2024-01-05 10:00", periods=2, freq="10min")
    monday = pd.date_range("2024-01-08 10:00", periods=8, freq="10min")
    scores = np.full(10, 0.51)
    scores[0] = 0.01
    result = backtest_alpha_portfolio(
        {"A": _frame(friday.append(monday), np.full(10, 100_000.0))},
        {"A": scores},
        tickers=["A"],
        initial_capital=10_000.0,
        engine=PortfolioEngine(
            enter_th=0.8, exit_th=0.5, equal_weight=True, ignore_regime=True, rank_mode=False,
            rebalance_every=1, fee_rate=0.0, slippage=0.0, overnight_short_rate=0.365,
        ),
        include_equity_path=True,
    )
    assert result["n_trades"] == 2
    assert result["overnight_cost"] == pytest.approx(30.0)
    assert result["equity_path"][:3] == pytest.approx([10_000, 10_000, 9970])


def test_drawdown_liquidates_before_next_scheduled_rebalance():
    index = pd.date_range("2024-01-05 10:00", periods=10, freq="10min")
    bars = _frame(index, np.full(10, 100_000.0))
    bars.loc[index[1], "close"] = 50.0
    bars.loc[index[2]:, ["open", "close"]] = 50.0
    result = backtest_alpha_portfolio(
        {"A": bars},
        {"A": np.full(10, 0.9)},
        tickers=["A"],
        initial_capital=10_000.0,
        engine=PortfolioEngine(
            allow_short=False, equal_weight=True, ignore_regime=True, rank_mode=False,
            fee_rate=0.0, slippage=0.0,
        ),
    )
    assert result["n_trades"] == 2
    assert result["engine"]["margin_usage_last"] == 0.0


def test_terminal_cost_reserve_does_not_report_an_unexecuted_trade():
    index = pd.date_range("2024-01-05 10:00", periods=10, freq="10min")
    test_args = {
        "tickers": ["A"],
        "initial_capital": 10_000.0,
        "engine": PortfolioEngine(
            allow_short=False, equal_weight=True, ignore_regime=True, rank_mode=False,
            fee_rate=0.01, slippage=0.0,
        ),
        "include_equity_path": True,
    }
    bars = {"A": _frame(index, np.full(10, 100_000.0))}
    scores = {"A": np.full(10, 0.9)}
    before = backtest_alpha_portfolio(bars, scores, **test_args)
    reserved = backtest_alpha_portfolio(bars, scores, reserve_exit_cost=True, **test_args)
    assert reserved["n_trades"] == before["n_trades"] == 1
    assert reserved["estimated_exit_cost"] == pytest.approx(99.0)
    assert reserved["equity_path"][-1] == pytest.approx(before["equity_path"][-1] - 99.0)


@pytest.mark.parametrize("weight_mode", ["z_sigma", "finrlx"])
def test_long_only_allocation_does_not_open_shorts(weight_mode):
    engine = PortfolioEngine(
        weight_mode=weight_mode, allow_short=False, ignore_regime=True, use_meta_size=True
    )
    weights = engine.weights_from_scores(
        np.array([0.1, 0.3, 0.7, 0.9]), np.full(4, 0.01),
        breadth_pos=0.5, median_short=0.0, max_rvol=1.0, mean_htf=0.0, mean_adx=0.25,
        prev_w=np.array([0.0, 0.0, 0.4, 0.4]), meta_proba=np.full(4, 0.8),
    )
    assert np.all(weights >= 0.0)
    assert np.any(weights > 0.0)


def test_tied_cross_section_does_not_create_ranked_trades():
    engine = PortfolioEngine(rank_mode=True, ignore_regime=True, equal_weight=True)
    weights = engine.weights_from_scores(
        np.full(4, 0.55), np.full(4, 0.01),
        breadth_pos=0.5, median_short=0.0, max_rvol=1.0, mean_htf=0.0, mean_adx=0.25,
    )
    assert not np.any(weights)


def test_no_trade_rerun_replaces_previous_trade_artifacts(tmp_path):
    index = pd.date_range("2024-01-05 10:00", periods=10, freq="10min")
    frames = {"A": _frame(index, np.full(10, 100_000.0))}
    engine = PortfolioEngine(
        enter_th=0.8, allow_short=False, equal_weight=True, ignore_regime=True, rank_mode=False,
    )

    def run(score):
        return backtest_alpha_portfolio(
            frames, {"A": np.full(10, score)}, tickers=["A"], engine=engine, out_dir=tmp_path
        )

    assert run(0.9)["n_trades"] == 1
    assert len(pd.read_parquet(tmp_path / "trades.parquet")) == 1
    assert run(0.5)["n_trades"] == 0
    assert pd.read_parquet(tmp_path / "trades.parquet").empty
    assert pd.read_csv(tmp_path / "trades.csv").empty
