from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from traider.eval.metrics import max_drawdown, summarize_equity_path
from traider.eval.walk_forward import list_month_slices


def test_list_month_slices_marks_holdout():
    idx = pd.date_range("2024-01-15", "2024-06-20", freq="D")
    df = pd.DataFrame({"close": np.arange(len(idx))}, index=idx)
    frames = {"A": df, "B": df.copy()}
    slices = list_month_slices(frames, holdout_months=2)
    assert [s.tag for s in slices] == [
        "2024-01",
        "2024-02",
        "2024-03",
        "2024-04",
        "2024-05",
        "2024-06",
    ]
    assert [s.is_holdout for s in slices] == [False, False, False, False, True, True]


def test_expanding_train_val_test_cuts_have_embargo_gaps():
    from traider.eval.walk_forward import expanding_train_val_test_cuts

    idx = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    folds = expanding_train_val_test_cuts(
        idx,
        train_months=12,
        val_months=2,
        test_months=1,
        step_months=1,
        embargo=pd.Timedelta(days=5),
    )
    assert len(folds) >= 8
    f0 = folds[0]
    assert f0["train_end"] <= f0["val_start"]
    assert f0["val_end"] <= f0["test_start"]
    assert (f0["val_start"] - f0["train_end"]) >= pd.Timedelta(days=5)
    assert (f0["test_start"] - f0["val_end"]) >= pd.Timedelta(days=5)


def test_max_drawdown_and_summary():
    eq = np.array([100.0, 110.0, 105.0, 120.0, 90.0, 95.0])
    assert max_drawdown(eq) == pytest.approx(90 / 120 - 1.0)
    times = [1_700_000_000 + i * 86400 for i in range(len(eq))]
    out = summarize_equity_path(eq, times=times, initial_capital=100.0)
    assert out["ret"] == pytest.approx(95 / 100 - 1.0)
    assert out["n_days"] == 6
    assert out["max_dd"] < 0
