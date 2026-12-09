from __future__ import annotations

import pytest

from traider.eval.metrics import top_days_profit_share


def test_top_days_profit_share_on_simple_path():
    equity = [100.0, 110.0, 120.0, 130.0, 125.0, 126.0]
    times = [1_700_000_000 + i * 86400 for i in range(len(equity))]
    out = top_days_profit_share(equity, times=times, top_n=2)
    assert out["n_days"] == 5
    assert out["total_ret"] == pytest.approx(0.26)
    assert out["top_n_share_of_gains"] > 0.5


def test_initial_capital_is_drawdown_anchor_and_ruin_counts_once():
    import numpy as np

    from traider.eval.metrics import daily_equity_returns, summarize_equity_path

    equity = np.array([90.0, 0.0, 0.0])
    days = np.array([1, 2, 3])
    assert daily_equity_returns(equity, days, initial_capital=100) == pytest.approx([-0.1, -1.0, 0.0])
    assert summarize_equity_path([90], day_ids=days[:1], initial_capital=100)["max_dd"] == pytest.approx(-0.1)


def test_year_target_uses_observed_year_and_intraday_drawdown():
    import numpy as np

    from traider.eval.metrics import trailing_year_performance

    days = np.arange(
        np.datetime64("2025-01-03"), np.datetime64("2026-01-04"), dtype="datetime64[D]"
    ).astype(np.int64)
    equity = np.linspace(100, 610, len(days))
    no_dd = trailing_year_performance(equity, days, initial_capital=100)
    assert no_dd is not None
    assert no_dd["ret"] == pytest.approx(5.1)
    assert no_dd["max_dd"] == 0
    assert trailing_year_performance(equity[30:], days[30:], initial_capital=100) is None
    equity[80] = equity[79] * 0.9
    with_dd = trailing_year_performance(equity, days, initial_capital=100)
    assert with_dd["max_dd"] == pytest.approx(-0.1)
