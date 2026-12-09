from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from traider.models.cross_sectional import rl_training as rl
from traider.models.cross_sectional.dataset import DailyPanel, RL_FEATURE_NAMES


def _panel(days=800, assets=15):
    rng = np.random.default_rng(16)
    dates = pd.bdate_range("2020-01-02", periods=days)
    close = 100 * np.cumprod(1 + rng.normal(0.0005, 0.008, (days, assets)), axis=0)
    opening = close * (1 + rng.normal(0, 0.003, close.shape))
    x = rng.normal(0, 0.10, (days, assets, len(RL_FEATURE_NAMES))).astype(np.float32)
    return DailyPanel(dates, opening, close, x, np.empty((days, assets, 0)), np.ones(days), x[..., 0], {})


def test_same_simulated_cash_and_net_entry_reward():
    panel = _panel(days=25, assets=6)
    panel.open[:] = panel.close[:] = 100.0
    candidates, _ = rl._portfolios(panel)
    rewards = rl._transition_rewards(panel, candidates, np.array([10]), list("ABCDEF"))
    assert rewards[0, 0, 0] == 0.0
    assert rewards[0, 0, 1] < 0.0  # entry cost, reflected in the same execution engine
    assert rewards[0, 1, 0] < 0.0  # exit cost when the previous sleeve held stock
    assert rewards[0, 1, 1] == pytest.approx(0.0, abs=1e-10)


def test_single_shared_portfolio_model_and_chronological_report(monkeypatch, tmp_path):
    tickers = [f"T{i:02}" for i in range(15)]
    panel = _panel()
    def load(*_args, **kwargs):
        assert kwargs["technical_indicators"]
        return panel
    monkeypatch.setattr(rl, "load_panel", load)
    report = rl.train_portfolio_rl(tickers, tmp_path, tmp_path, epochs=6)
    protocol = report["protocol"]
    assert protocol["training_label_final_session"] < protocol["validation_start"]
    assert protocol["validation_end"] < protocol["holdout_start"]
    assert protocol["holdout_policy_evaluations"] == 1
    assert protocol["gamma"] == 0.60
    assert protocol["downside_penalty"] == 0.50
    assert protocol["exposure_penalty_pct_points"] == 0.10
    assert protocol["ticker_checkpoints"] == 0
    assert len(report["validation"]["windows"]) == 3
    assert set(report["asset_coverage"]) == set(tickers)
    assert set(report["benchmarks"]) == {"cash", "buy_hold", "momentum", "equal_weight_matched"}
    assert len(list(tmp_path.glob("*.pt"))) == 1
    checkpoint = torch.load(report["checkpoint"], weights_only=True)
    assert checkpoint["network_config"]["inputs"] == 3 * len(RL_FEATURE_NAMES) + 2 * len(rl.ACTION_NAMES)
    assert checkpoint["tickers"] == tickers


def test_exposure_penalty_favors_cash_when_q_advantage_is_small():
    panel = _panel(days=12, assets=6)
    factors, raw = rl._portfolios(panel)

    class NearlyEqualQ(torch.nn.Module):
        def forward(self, inputs):
            q = torch.zeros((len(inputs), 1))
            q[1:] = 0.03
            return q

    model = NearlyEqualQ()
    states = np.nan_to_num(raw).astype(np.float32)
    _, exposure_v1, actions_v1 = rl._policy(model, states, factors, exposure_penalty=0.0)
    _, exposure_v2, actions_v2 = rl._policy(model, states, factors)
    assert np.count_nonzero(exposure_v1) == len(actions_v1)
    assert np.count_nonzero(exposure_v2) == 0
    assert actions_v2 == [0] * len(actions_v2)
