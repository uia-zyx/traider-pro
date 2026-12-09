"""Causal trend sleeves: action generators and val-filter compatibility."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from traider.rl.env import ACTION_TO_EXPOSURE, FLAT_ACTION  # noqa: E402
from traider.rl.trend import donchian_actions, momentum_actions  # noqa: E402


def test_donchian_and_momentum_produce_valid_actions():
    rng = np.random.default_rng(0)
    close = 100 * np.cumprod(1.0 + rng.normal(0, 0.01, size=400))
    for acts in (donchian_actions(close, lookback=48), momentum_actions(close, lookback=96)):
        assert acts.dtype == np.int64
        assert len(acts) == len(close)
        assert set(np.unique(acts)).issubset(set(range(len(ACTION_TO_EXPOSURE))))
        # lookback prefix stays flat
        assert np.all(acts[:40] == FLAT_ACTION)
