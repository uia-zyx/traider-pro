from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from traider.research.policy_benchmark import prepare_learning_panel, simulate, split_masks


def _panel() -> pd.DataFrame:
    opens = np.linspace(95, 155, 110)
    return pd.concat(
        {
            "SBER": pd.DataFrame(
                {
                    "open": opens,
                    "high": opens + 2,
                    "low": opens - 2,
                    "close": opens + 1,
                    "volume": 500.0,
                },
                index=pd.date_range("2025-01-01", periods=len(opens), freq="D"),
            )
        },
        axis=1,
    )


def test_signal_precedes_execution_and_payoff():
    bars = _panel()
    execution_date = bars.index[70]
    original = prepare_learning_panel(bars)
    changed = bars.copy()
    changed.loc[execution_date:, ("SBER", "close")] *= 2.0
    modified = prepare_learning_panel(changed)
    row = original.dates.get_loc(execution_date)
    np.testing.assert_array_equal(original.inputs[row], modified.inputs[row])
    assert not np.array_equal(original.inputs[row + 1], modified.inputs[row + 1])
    assert original.returns[row, 0] == pytest.approx(
        bars.loc[bars.index[71], ("SBER", "open")] / bars.loc[execution_date, ("SBER", "open")] - 1
    )


def test_outcomes_touching_next_partition_are_purged():
    bars = _panel()
    panel = prepare_learning_panel(bars)
    val_start, test_start, test_end = bars.index[[72, 81, 103]]
    train, val, test = split_masks(panel, val_start, test_start, test_end)
    assert panel.realized_dates[train].max() < val_start
    assert panel.dates[val].min() == val_start
    assert panel.realized_dates[val].max() < test_start
    assert panel.dates[test].min() == test_start
    assert panel.realized_dates[test].max() < test_end
    assert not (train & val | val & test | train & test).any()


def test_simulation_charges_final_exit_and_no_churn_for_static_position():
    result = simulate(np.ones((2, 1)), np.array([[0.2], [-0.1]]), fee_bps=10.0)
    expected_growth = 1.2 * 0.9 * (1.0 - 0.001) / (1.0 + 0.001)
    assert result.metrics()["ret"] == pytest.approx(expected_growth - 1.0)
    assert result.n_orders == 2
    assert result.invested_fraction == 1.0


def test_flat_policy_has_zero_cost_and_unlevered_exposure():
    assert simulate(np.zeros((2, 1)), np.array([[0.2], [-0.1]]), fee_bps=20.0).metrics()["ret"] == 0
    with pytest.raises(ValueError, match="long-only"):
        simulate(np.array([[0.6, 0.6]]), np.zeros((1, 2)), fee_bps=10.0)
