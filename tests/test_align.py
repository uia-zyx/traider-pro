from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from traider.data.align import align_ticker_frames


def _df(idx: pd.DatetimeIndex, close: float = 100.0) -> pd.DataFrame:
    n = len(idx)
    return pd.DataFrame(
        {
            "open": np.full(n, close),
            "high": np.full(n, close * 1.01),
            "low": np.full(n, close * 0.99),
            "close": np.full(n, close),
            "volume": np.full(n, 1e6),
            "feature_x": np.arange(n, dtype=np.float32),
        },
        index=idx,
    )


def test_outer_align_ffills_and_marks_missing():
    a = pd.date_range("2024-01-01 10:00", periods=5, freq="10min")
    # B misses the middle bar
    b_idx = a.delete(2)
    dfs = {"A": _df(a, 100.0), "B": _df(b_idx, 200.0)}
    idx, aligned, missing = align_ticker_frames(dfs, ["A", "B"], how="outer")
    assert len(idx) == 5
    assert missing.shape == (5, 2)
    assert bool(missing[2, 1]) is True
    assert bool(missing[2, 0]) is False
    # ffill preserved last known close for B
    assert float(aligned["B"]["close"].iloc[2]) == 200.0
    # feature was ffilled from previous bar (index 1 → value 1)
    assert float(aligned["B"]["feature_x"].iloc[2]) == 1.0


def test_inner_align_drops_gaps():
    a = pd.date_range("2024-01-01 10:00", periods=5, freq="10min")
    b_idx = a.delete(2)
    dfs = {"A": _df(a), "B": _df(b_idx)}
    idx, aligned, missing = align_ticker_frames(dfs, ["A", "B"], how="inner")
    assert len(idx) == 4
    assert not missing.any()
    assert len(aligned["A"]) == 4


def test_no_overlap_raises():
    a = pd.date_range("2024-01-01", periods=3, freq="D")
    b = pd.date_range("2025-01-01", periods=3, freq="D")
    with pytest.raises(ValueError, match="overlapping"):
        align_ticker_frames({"A": _df(a), "B": _df(b)}, ["A", "B"])


def test_row_tail_would_misalign_but_time_join_does_not():
    """Regression: iloc[-min_len:] pairs by position; time-join pairs by calendar."""
    short = pd.date_range("2024-01-03", periods=3, freq="D")
    long = pd.date_range("2024-01-01", periods=5, freq="D")
    dfs = {
        "S": _df(short, 10.0),
        "L": pd.DataFrame(
            {
                "open": [1, 2, 3, 4, 5],
                "high": [1, 2, 3, 4, 5],
                "low": [1, 2, 3, 4, 5],
                "close": [1.0, 2.0, 3.0, 4.0, 5.0],
                "volume": [1e6] * 5,
                "feature_x": [0, 1, 2, 3, 4],
            },
            index=long,
        ),
    }
    idx, aligned, _ = align_ticker_frames(dfs, ["S", "L"], how="inner")
    assert list(idx) == list(short)
    assert aligned["L"]["close"].tolist() == [3.0, 4.0, 5.0]
