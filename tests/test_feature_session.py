from __future__ import annotations

import pandas as pd

from traider.features.v4 import session_bars_for_index


def test_session_bars_scales_with_bar_size():
    idx_10m = pd.date_range("2024-01-02 10:00", periods=20, freq="10min")
    idx_30m = pd.date_range("2024-01-02 10:00", periods=20, freq="30min")
    idx_60m = pd.date_range("2024-01-02 10:00", periods=20, freq="60min")
    assert session_bars_for_index(idx_10m) == 54
    assert session_bars_for_index(idx_30m) == 18
    assert session_bars_for_index(idx_60m) == 9
