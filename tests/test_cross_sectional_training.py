import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from traider.models.cross_sectional.dataset import HORIZONS, RL_FEATURE_NAMES, _daily, build_panel
from traider.models.cross_sectional.training import time_split


def test_panel_features_are_causal_and_labels_start_at_next_open():
    dates = pd.bdate_range("2022-01-03", periods=190)
    frames = {}
    for i, ticker in enumerate(["SBER", "LKOH", "GAZP"]):
        sequence = np.arange(len(dates), dtype=float) + 10 * (i + 1)
        frames[ticker] = pd.DataFrame({
            "open": 100 + sequence,
            "high": 105 + sequence,
            "low": 99 + sequence,
            "close": 104 + sequence,
            "volume": 200_000 + sequence,
        }, index=dates)
    panel = pd.concat(frames, axis=1)
    original = build_panel(panel)
    decision = 150
    modified = panel.copy()
    modified.iloc[decision + 1:] *= 1.10
    assert np.allclose(original.x[:decision + 1], build_panel(modified).x[:decision + 1], equal_nan=True)
    for position, horizon in enumerate(HORIZONS):
        price = frames["SBER"]["open"].iloc
        assert original.y[decision, 0, position] == pytest.approx(
            price[decision + 1 + horizon] / price[decision + 1] - 1
        )
    assert np.isnan(original.y[-1]).all()

    full = build_panel(panel, technical_indicators=True)
    full_modified = build_panel(modified, technical_indicators=True)
    assert full.x.shape[-1] == len(RL_FEATURE_NAMES) == 40
    assert np.isfinite(full.x[decision]).all()
    assert np.allclose(full.x[:decision + 1], full_modified.x[:decision + 1], equal_nan=True)


def test_daily_uses_reported_turnover_when_archive_prices_and_volume_use_different_units():
    bars = pd.DataFrame({
        "begin": pd.to_datetime(["2025-11-18 10:00", "2025-11-18 10:10"]),
        "open": [100.0, 101.0], "high": [102.0, 104.0], "low": [98.0, 100.0],
        "close": [101.0, 103.0], "volume": [20, 10], "value": [20_000.0, np.nan],
    })
    daily = _daily(bars)
    assert daily["turnover"].iat[0] == 21_030.0
    assert daily["open"].iat[0] == 100.0
    assert daily["close"].iat[0] == 103.0


def test_training_labels_finish_before_validation_and_holdout():
    dates = pd.bdate_range("2022-01-03", "2026-12-08")
    split = time_split(dates)
    last = np.flatnonzero(split.train)[-1]
    assert last + 1 + max(HORIZONS) == split.validation.start - 1
    assert not split.train[split.validation.start:].any()
    assert split.validation.stop == split.holdout.start
    assert dates[split.holdout.start] >= dates[-1] - pd.DateOffset(years=1)
