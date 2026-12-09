import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from traider.models.cross_sectional.dataset import HORIZONS, build_panel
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


def test_training_labels_finish_before_validation_and_holdout():
    dates = pd.bdate_range("2022-01-03", "2026-12-08")
    split = time_split(dates)
    last = np.flatnonzero(split.train)[-1]
    assert last + 1 + max(HORIZONS) == split.validation.start - 1
    assert not split.train[split.validation.start:].any()
    assert split.validation.stop == split.holdout.start
    assert dates[split.holdout.start] >= dates[-1] - pd.DateOffset(years=1)
