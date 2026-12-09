from __future__ import annotations

import pandas as pd

from traider.features.v4 import build_features_v4, session_bars_for_index


def test_session_bars_scales_with_bar_size():
    idx_10m = pd.date_range("2024-01-02 10:00", periods=20, freq="10min")
    idx_30m = pd.date_range("2024-01-02 10:00", periods=20, freq="30min")
    idx_60m = pd.date_range("2024-01-02 10:00", periods=20, freq="60min")
    assert session_bars_for_index(idx_10m) == 54
    assert session_bars_for_index(idx_30m) == 18
    assert session_bars_for_index(idx_60m) == 9


def test_known_interval_features_do_not_change_when_appending_future_bars():
    historical = pd.date_range("2024-01-02 10:00", periods=15, freq="10min")
    future = pd.date_range("2024-01-03 10:00", periods=20, freq="60min")
    index = historical.append(future)
    candles = pd.DataFrame({"close": list(range(100, 135)), "volume": 100}, index=index)
    candles.loc[historical[-1], "volume"] = 0

    precomputed = build_features_v4(candles.iloc[::-1], bar_minutes=10)
    fresh = build_features_v4(candles.loc[historical], bar_minutes=10)

    pd.testing.assert_frame_equal(precomputed.loc[fresh.index], fresh)
    assert fresh["volume"].iloc[-1] == 0.0
