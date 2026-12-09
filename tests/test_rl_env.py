"""Single-ticker RL env invariants (no training)."""
from __future__ import annotations

import numpy as np
import pytest

gymnasium = pytest.importorskip("gymnasium")

from traider.rl.env import ACTION_TO_EXPOSURE, N_ACTIONS, SingleStockTradingEnv  # noqa: E402
from traider.rl.features import standardize_causal  # noqa: E402


def test_standardize_causal_no_lookahead_shift():
    x = np.arange(20, dtype=np.float64).reshape(20, 1)
    z = standardize_causal(x)
    assert z.shape == (20, 1)
    assert abs(float(z[0, 0])) < 1e-6


def test_env_step_and_spaces():
    n, d = 80, 8
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(n, d)).astype(np.float32)
    px = 100 + np.cumsum(rng.normal(0, 0.2, size=n))
    env = SingleStockTradingEnv(
        feats,
        px,
        px,
        np.full(n, 1e6),
        leverage=2.0,
        episode_length=20,
        randomize_start=False,
        seed=0,
    )
    obs, info = env.reset(options={"start": 0})
    assert env.action_space.n == N_ACTIONS
    assert obs.shape == env.observation_space.shape
    assert info["equity"] == pytest.approx(1_000_000.0)
    terminated = truncated = False
    for _ in range(25):
        obs, reward, terminated, truncated, info = env.step(N_ACTIONS - 1)  # full long
        assert np.isfinite(reward)
        assert "equity" in info
        assert "weight" in info
        if terminated or truncated:
            break
    assert truncated is True
    assert terminated is False


def test_env_leverage_long_reaches_target():
    """With bcs_discount margin, long weight should approach +leverage."""
    n, d = 40, 4
    px = np.full(n, 100.0)
    feats = np.zeros((n, d), dtype=np.float32)
    env = SingleStockTradingEnv(
        feats,
        px,
        px,
        np.full(n, 1e9),
        leverage=5.0,
        episode_length=10,
        randomize_start=False,
        weight_deadband=0.0,
        max_bar_participation=1.0,
        seed=0,
    )
    env.reset(options={"start": 0})
    long_action = list(ACTION_TO_EXPOSURE).index(1.0)
    _obs, _r, _term, _trunc, info = env.step(long_action)
    assert info["weight"] == pytest.approx(5.0, rel=0.15, abs=0.5)


def test_long_flat_hold_reward_not_dominated_by_hold_drag():
    """Trend holds must stay learnable: uncapped hold drag swamps log-equity reward."""
    n, d = 220, 4
    px = np.full(n, 100.0)
    feats = np.zeros((n, d), dtype=np.float32)
    env = SingleStockTradingEnv(
        feats,
        px,
        px,
        np.full(n, 1e9),
        leverage=1.0,
        fee_rate=0.0,
        slippage=0.0,
        cost_penalty=0.0,
        episode_length=200,
        randomize_start=False,
        weight_deadband=1.0,  # no rebalance churn once in position
        max_bar_participation=1.0,
        seed=0,
    )
    env.reset(options={"start": 0})
    long_action = list(ACTION_TO_EXPOSURE).index(1.0)
    rewards: list[float] = []
    for _ in range(200):
        _obs, reward, terminated, truncated, _info = env.step(long_action)
        rewards.append(float(reward))
        if terminated or truncated:
            break
    # After entry, flat market → log equity ≈ 0. Hold drag must not erase trend learning.
    assert sum(rewards) > -0.05, f"hold drag too large: sum(rewards)={sum(rewards):.4f}"


def test_env_charges_overnight_on_day_change():
    n, d = 40, 4
    px = np.full(n, 100.0)
    feats = np.zeros((n, d), dtype=np.float32)
    # Two calendar days: bars 0..19 day1, 20..39 day2
    times = np.array(
        [1_700_000_000 + i * 3600 for i in range(20)]
        + [1_700_000_000 + 86_400 + i * 3600 for i in range(20)],
        dtype=np.int64,
    )
    env = SingleStockTradingEnv(
        feats,
        px,
        px,
        np.full(n, 1e9),
        leverage=2.0,
        fee_rate=0.0,
        slippage=0.0,
        cost_penalty=0.0,
        episode_length=30,
        randomize_start=False,
        weight_deadband=1.0,
        max_bar_participation=1.0,
        overnight_borrow_rate=0.20,
        overnight_short_rate=0.10,
        bar_times=times,
        seed=0,
    )
    env.reset(options={"start": 0})
    short_action = list(ACTION_TO_EXPOSURE).index(-1.0)
    financing_paid = 0.0
    for _ in range(25):
        _obs, _r, term, trunc, info = env.step(short_action)
        financing_paid += float(info.get("overnight_paid") or 0.0)
        if term or trunc:
            break
    assert financing_paid > 0.0


def test_next_open_trade_uses_only_completed_volume_and_marks_last_bar():
    n = 12
    price = np.full(n, 100.0)
    volume = np.full(n, 1_000_000.0)
    volume[0] = 0.0
    env = SingleStockTradingEnv(
        np.zeros((n, 2)), price, price, volume,
        episode_length=None, randomize_start=False,
    )
    env.reset()
    long = ACTION_TO_EXPOSURE.index(1.0)
    _, _, _, _, first = env.step(long)
    _, _, _, _, second = env.step(long)
    assert first["n_orders"] == 0
    assert second["n_orders"] == 1
    for _ in range(n - 3):
        _, _, terminated, truncated, info = env.step(long)
    assert not terminated
    assert truncated
    assert info["t"] == n - 1


def test_overnight_cost_debits_the_position_carried_into_the_open():
    n = 12
    price = np.full(n, 100.0)
    env = SingleStockTradingEnv(
        np.zeros((n, 2)), price, price, np.full(n, 1e9),
        day_ids=np.r_[0, 0, np.full(n - 2, 3)],
        overnight_short_rate=0.1, fee_rate=0.0, slippage=0.0,
        episode_length=None, randomize_start=False,
    )
    short = ACTION_TO_EXPOSURE.index(-1.0)
    flat = ACTION_TO_EXPOSURE.index(0.0)
    env.reset()
    env.step(short)
    _, _, _, _, close_short = env.step(flat)
    assert close_short["overnight_paid"] == pytest.approx(1_000_000 * 0.1 * 3 / 365)
    assert close_short["weight"] == 0.0

    env.reset()
    env.step(flat)
    _, _, _, _, open_short = env.step(short)
    assert open_short["overnight_paid"] == 0.0
    assert open_short["weight"] < 0.0


def test_ohlcv_snapshot_keeps_aggregation_unchanged_after_bars_are_appended(monkeypatch, tmp_path):
    import pandas as pd

    from traider.rl import features

    begin = pd.date_range("2025-01-03 10:00", periods=214, freq="10min")
    price = 100.0 + np.arange(begin.size)
    raw = pd.DataFrame({
        "begin": begin, "open": price, "close": price, "high": price, "low": price,
        "volume": np.ones(begin.size),
    })
    current = raw.iloc[:-1]
    monkeypatch.setattr(features, "load_backup_ohlcv", lambda *args, **kwargs: current)
    snapshot = features.load_ohlcv("SBER", tmp_path, interval_minutes=60)
    current = raw
    replay = features.load_ohlcv(
        "SBER", tmp_path, interval_minutes=60, data_as_of=snapshot.attrs["data_as_of"],
    )
    pd.testing.assert_frame_equal(replay, snapshot)
    assert features.load_ohlcv("SBER", tmp_path, interval_minutes=60).iloc[-1].close > replay.iloc[-1].close
