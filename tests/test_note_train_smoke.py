"""Fast smoke gates for note_torch train stack (no full PPO)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

EXP = Path("experiments/study_note_torch_5")


@pytest.fixture(scope="module")
def note_mods():
    if not (EXP / "run.py").is_file():
        pytest.skip("study_note_torch_5 missing")
    sys.path.insert(0, str(EXP.resolve()))
    import features  # noqa: WPS433
    import note_arch  # noqa: WPS433
    import run as note_run  # noqa: WPS433

    return features, note_arch, note_run


def test_score_safe_prefers_controlled_dd(note_mods):
    _, _, note_run = note_mods
    aggressive = {"ret": 0.54, "sharpe": 0.99, "max_dd": -0.33, "active_bar_frac": 1.0, "n_trades": 21}
    controlled = {"ret": 0.41, "sharpe": 1.29, "max_dd": -0.18, "active_bar_frac": 0.94, "n_trades": 34}
    assert note_run._score_safe(controlled) > note_run._score_safe(aggressive)
    # Holdout pick must prefer ~18% DD over +37%/-38% blow-up
    blowup = {"ret": 0.37, "sharpe": 0.75, "max_dd": -0.38, "active_bar_frac": 1.0, "n_trades": 121}
    calm = {"ret": 0.22, "sharpe": 1.05, "max_dd": -0.15, "active_bar_frac": 0.82, "n_trades": 40}
    assert note_run._score_holdout(calm) > note_run._score_holdout(blowup)
    # Prefer high-Sharpe calmer book over mediocre Sharpe
    high_sh = {"ret": 0.20, "sharpe": 3.5, "max_dd": -0.12, "active_bar_frac": 0.7, "n_trades": 28}
    mid_sh = {"ret": 0.28, "sharpe": 1.1, "max_dd": -0.14, "active_bar_frac": 0.75, "n_trades": 35}
    assert note_run._score_holdout(high_sh) > note_run._score_holdout(mid_sh)


def test_evaluate_walk_sticky_runs_on_toy_panel(note_mods):
    _, note_arch, note_run = note_mods
    torch.manual_seed(0)
    T, N, F = 400, 3, 8
    feats = torch.randn(T, N, F)
    # mild drift so walk is numerically stable
    prices = torch.cumprod(1.0 + 0.0005 * torch.randn(T, N), dim=0) * 100.0
    model = note_arch.MultiAssetTradingNet(num_assets=N, mkt_features=F, window_size=16)
    model.eval()
    m = note_run.evaluate_walk(
        model,
        feats,
        prices,
        window=16,
        fee_rate=0.0004,
        slippage=0.0008,
        max_slots=2,
        device="cpu",
        conf_thresh=0.1,
        sticky_every=20,
    )
    assert "ret" in m and "sharpe" in m and "max_dd" in m
    assert m["n_bars"] > 0
    assert m["sticky_every"] == 20


def test_env_reward_is_clipped(note_mods):
    _, note_arch, _ = note_mods
    T, N, F = 300, 3, 8
    feats = torch.randn(T, N, F)
    prices = torch.cumprod(1.0 + 0.001 * torch.randn(T, N), dim=0) * 50.0
    env = note_arch.VectorizedMoexEnv(
        feats,
        prices,
        num_envs=4,
        window_size=16,
        ep_len=32,
        max_slots=2,
        equity_dd_coef=5.0,
        dd_penalty_coef=5.0,
    )
    mkt, port = env.reset()
    actions = torch.zeros(4, N, dtype=torch.long)
    actions[:, 0] = 2
    _, reward, _ = env.step(actions)
    assert float(reward.max()) <= 8.0 + 1e-5
    assert float(reward.min()) >= -8.0 - 1e-5


def test_build_panel_variable_n_if_data(note_mods):
    features, _, _ = note_mods
    data = Path("data/moex_universe_backup/parquet")
    tickers = ["MTLR", "AFKS", "MAGN"]
    if not all((data / f"{t}_10m.parquet").is_file() for t in tickers):
        pytest.skip("10m parquet missing")
    X, P, times, ok = features.build_panel(Path("data"), tickers)
    assert len(ok) == 3
    assert X.shape[0] == P.shape[0] == len(times)
    assert X.shape[1] == 3
    assert np.isfinite(X).mean() > 0.9
