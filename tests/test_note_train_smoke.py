"""Fast smoke gates for note_torch train stack (no full PPO)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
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
    # Validation prefers a controlled drawdown over the larger gain.
    blowup = {"ret": 0.37, "sharpe": 0.75, "max_dd": -0.38, "active_bar_frac": 1.0, "n_trades": 121}
    calm = {"ret": 0.22, "sharpe": 1.05, "max_dd": -0.15, "active_bar_frac": 0.82, "n_trades": 40}
    assert note_run._score_validation(calm) > note_run._score_validation(blowup)
    # Prefer high-Sharpe calmer book over mediocre Sharpe
    high_sh = {"ret": 0.20, "sharpe": 3.5, "max_dd": -0.12, "active_bar_frac": 0.7, "n_trades": 28}
    mid_sh = {"ret": 0.28, "sharpe": 1.1, "max_dd": -0.14, "active_bar_frac": 0.75, "n_trades": 35}
    assert note_run._score_validation(high_sh) > note_run._score_validation(mid_sh)


def test_daily_sharpe_uses_session_closes(note_mods):
    _, _, note_run = note_mods
    day_ids = np.array([1, 1, 2, 2, 3])
    metrics = note_run._summarize_equity([1.0, 0.6, 1.1, 1.9, 0.99, 1.089], day_ids)
    returns = np.array([0.1, -0.1, 0.1])
    assert metrics["n_days"] == 3
    assert metrics["sharpe"] == pytest.approx(returns.mean() / returns.std(ddof=1) * np.sqrt(252))
    assert metrics["max_dd"] == pytest.approx(0.99 / 1.9 - 1.0)


def test_validation_windows_chain_returns_at_session_boundaries(note_mods):
    _, _, note_run = note_mods
    equity = [1.0, 1.01, 1.03, 1.04, 1.08, 1.07, 1.10, 1.13, 1.14, 1.19]
    days = np.array([1, 1, 2, 3, 3, 4, 5, 6, 6])
    windows = note_run._session_subwindows(equity, days, 3)
    assert [window["n_days"] for window in windows] == [2, 2, 2]
    assert [window["ret"] for window in windows] == pytest.approx([
        1.04 - 1, 1.10 / 1.04 - 1, 1.19 / 1.10 - 1,
    ])
    assert np.prod([1 + window["ret"] for window in windows]) == pytest.approx(equity[-1])


def test_robust_validation_requires_positive_median_return_and_excess(note_mods):
    _, _, note_run = note_mods
    base = {"ret": 0.1, "sharpe": 2.0, "max_dd": -0.08, "n_trades": 14, "active_bar_frac": 0.5}
    benchmark = [{"ret": 0.02}] * 3
    one_good_window = {**base, "subwindows": [
        {"ret": -0.04, "sharpe": -0.5}, {"ret": 0.2, "sharpe": 6.0}, {"ret": -0.02, "sharpe": -0.5},
    ]}
    steady_outperformance = {**base, "subwindows": [
        {"ret": 0.04, "sharpe": 1.2}, {"ret": 0.03, "sharpe": 1.5}, {"ret": 0.01, "sharpe": 0.6},
    ]}
    misses_benchmark = {**base, "subwindows": [
        {"ret": 0.015, "sharpe": 1.2}, {"ret": 0.012, "sharpe": 1.5}, {"ret": 0.05, "sharpe": 0.5},
    ]}
    assert note_run._score_validation(one_good_window)[0] is True
    assert note_run._score_robust_validation(one_good_window, benchmark)[0] is False
    assert note_run._score_robust_validation(misses_benchmark, benchmark)[0] is False
    assert note_run._score_robust_validation(steady_outperformance, benchmark)[0] is True


def test_note_reports_all_missing_selected_tickers(note_mods, tmp_path):
    features, _, _ = note_mods
    with pytest.raises(FileNotFoundError, match="LKOH, SBER, GAZP"):
        features.build_execution_panel(tmp_path, ["LKOH", "SBER", "GAZP"])


def test_note_calendar_holdout_measures_an_observed_year(note_mods):
    _, _, note_run = note_mods
    days = note_run._session_ids(pd.bdate_range("2023-01-02", "2024-12-31"))
    cut_v, cut_h = note_run._split_indices(
        days, holdout_frac=0.20, holdout_months=12, val_frac=0.10, window=5, episode=20,
    )
    assert 0 < cut_v < cut_h
    assert str(days[cut_h]) == "2024-01-01"

    class CashPolicy:
        def eval(self):
            return self

        def act_live(self, *_args, **_kwargs):
            return torch.ones((1, 2), dtype=torch.long), None, None

    context_days = days[cut_h - 5:]
    features = torch.zeros(len(context_days), 2, 1)
    prices = torch.full((len(context_days), 2), 100.0)
    result = note_run.evaluate_walk(
        CashPolicy(), features, prices, window=5, fee_rate=0.001, slippage=0.0,
        max_slots=1, device="cpu", day_ids=context_days, report_trailing_year=True,
    )
    assert result["trailing_year"]["start"] == "2023-12-31"
    assert result["trailing_year"]["end"] == "2024-12-31"
    assert result["trailing_year"]["ret"] == 0.0
    assert result["trailing_year"]["max_dd"] == 0.0


def test_net_edge_labels_trade_next_open_and_keep_only_top_slot(note_mods):
    _, _, note_run = note_mods
    opens = torch.tensor([
        [1000.0, 10.0, 1000.0],
        [100.0, 100.0, 100.0],
        [102.0, 97.0, 100.0001],
        [104.0, 94.0, 100.0002],
    ])
    days = note_run._session_ids(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-02-01", "2024-03-01"]))
    args = {"horizons": (1, 2), "max_slots": 1, "trade_cost": 0.0012, "min_net_edge": 0.0004}
    no_borrow = note_run._net_edge_labels(opens, days, short_borrow_rate=0.0, **args)
    with_borrow = note_run._net_edge_labels(opens, days, short_borrow_rate=0.40, **args)
    assert no_borrow.tolist() == [[1, 0, 1]]
    assert with_borrow.tolist() == [[2, 1, 1]]
    assert note_run._net_edge_labels(
        torch.full_like(opens, 100.0), days, short_borrow_rate=0.0, **args,
    ).tolist() == [[1, 1, 1]]


def test_next_open_pnl_marks_existing_position_through_the_gap(note_mods):
    _, note_arch, _ = note_mods
    position = torch.tensor([0.0, 1.0])
    target = torch.tensor([1.0, 0.0])
    prev_close = torch.tensor([100.0, 100.0])
    next_open = torch.tensor([140.0, 110.0])
    next_close = torch.tensor([147.0, 50.0])
    pnl = note_arch.next_open_pnl(
        position, target, prev_close, next_open, next_close, cost=0.01, slot_weight=1.0,
    )
    assert pnl.item() == pytest.approx(1.10 * (1.0 + 0.05 - 0.02) - 1.0, abs=1e-6)


def test_short_borrow_uses_calendar_days_and_pre_open_positions(note_mods):
    _, note_arch, note_run = note_mods
    days = note_run._session_ids(pd.to_datetime(["2024-01-05", "2024-01-08"]))
    borrow = note_run._borrow_fractions(days, annual_rate=0.10)
    assert borrow.tolist() == pytest.approx([0.0, 0.3 / 365])
    price = torch.tensor([100.0])
    pnl = note_arch.next_open_pnl(
        torch.tensor([-1.0]), torch.tensor([0.0]), price, price, price,
        cost=0.0, slot_weight=1.0, borrow=borrow[-1],
    )
    assert pnl.item() == pytest.approx(-0.3 / 365, abs=1e-6)


def test_policy_settings_are_locked_before_holdout(note_mods, tmp_path, monkeypatch):
    _, _, note_run = note_mods
    sessions = pd.date_range("2024-01-01", periods=30, freq="B")
    times = [d + pd.Timedelta(minutes=10 * k) for d in sessions for k in range(10)]
    x = np.zeros((len(times), 2, 8), dtype=np.float32)
    p = np.full((len(times), 2), 100.0, dtype=np.float32)
    monkeypatch.setattr(note_run.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(note_run, "build_execution_panel", lambda *_: (x, p, p, times, ["A", "B"]))
    monkeypatch.setattr(note_run, "_cuda_cleanup", lambda: None)
    monkeypatch.setattr(note_run, "bc_pretrain", lambda *_, **__: None)
    monkeypatch.setattr(
        note_run, "_run_ppo_stage", lambda **kw: (None, 0.08, kw["sticky"], [])
    )
    monkeypatch.setattr(note_run, "evaluate_teacher_rule", lambda *_, **__: {
        "ret": 0.0, "sharpe": 0.0, "n_trades": 0,
    })
    holdout_calls = []
    val_calls = []
    holdout_start = note_run._session_ids([sessions[24]])[0]

    def evaluate(*_, conf_thresh, sticky_every, day_ids, **__):
        on_holdout = day_ids[0] == holdout_start
        candidate = (conf_thresh, sticky_every)
        (holdout_calls if on_holdout else val_calls).append(candidate)
        sharpe = -5.0 if on_holdout else 4.0 if candidate == (0.25, 54) else 1.0
        return {
            "ret": -0.10 if on_holdout else 0.1, "sharpe": sharpe, "max_dd": -0.1,
            "active_bar_frac": 0.3, "n_trades": 3,
            "conf_thresh": conf_thresh, "sticky_every": sticky_every,
        }

    monkeypatch.setattr(note_run, "evaluate_walk", evaluate)
    cfg = json.loads((EXP / "config.json").read_text())
    cfg.update(out_dir=str(tmp_path), ep_len=32, val_frac=0.20)
    result = note_run.train(cfg)
    assert len(set(val_calls)) > 1
    assert holdout_calls == [(0.25, 54)]
    assert result["best_val"]["sharpe"] == 4.0
    assert result["holdout"]["sharpe"] == -5.0
    assert result["validation_eligible"] is True
    assert result["holdout_eligible"] is False
    assert result["acceptable"] is False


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


def test_sticky_policy_marks_each_bar_before_switching_at_open(note_mods, tmp_path):
    _, _, note_run = note_mods

    class LongThenFlat:
        def eval(self):
            return self

        def act_live(self, _market, portfolio, hidden, **_):
            if hidden is None:
                return torch.tensor([[2]]), None, True
            assert portfolio[0, 0, 0, 2].item() == pytest.approx(2 / 30)
            return torch.tensor([[1]]), None, hidden

    prices = torch.tensor([[100.0], [130.0], [143.0], [100.0]])
    opens = torch.tensor([[100.0], [125.0], [132.0], [140.0]])
    bar_times = pd.date_range("2024-06-03 10:00:00", periods=4, freq="10min")
    equity_path = tmp_path / "holdout_equity.parquet"
    result = note_run.evaluate_walk(
        LongThenFlat(), torch.zeros(4, 1, 1), prices, window=1, fee_rate=0.01,
        slippage=0.0, max_slots=1, device="cpu", sticky_every=2, open_prices=opens,
        equity_path=equity_path, bar_times=bar_times,
    )
    expected = (130 / 125 - 0.01) * (143 / 130) * (140 / 143) * 0.99
    assert result["final_equity"] == pytest.approx(expected, abs=1e-6)
    assert result["n_trades"] == 2
    assert result["active_bar_frac"] == pytest.approx(2 / 3)
    path = pd.read_parquet(equity_path)
    assert list(path["equity"].iloc[[0, -1]]) == pytest.approx([1.0, expected], abs=1e-6)
    assert pd.to_datetime(path["time"], unit="s", utc=True).iloc[0].isoformat() == "2024-06-03T07:10:00+00:00"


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


def test_held_decision_reproduces_bar_fills_and_stops_at_episode_end(note_mods):
    _, note_arch, _ = note_mods
    prices = torch.tensor([[100.0 + 0.1 * k, 100.0 - 0.1 * k] for k in range(40)])
    opens = prices + torch.tensor([0.05, -0.07])
    borrow = torch.zeros(40)
    borrow[10] = 0.001
    features = torch.zeros(40, 2, 1)
    env_options = {
        "num_envs": 1, "window_size": 5, "ep_len": 6, "max_slots": 2,
        "open_prices": opens, "borrow_fractions": borrow,
    }
    per_bar = note_arch.VectorizedMoexEnv(features, prices, **env_options)
    held = note_arch.VectorizedMoexEnv(features, prices, **env_options)
    per_bar.t.fill_(8)
    held.t.fill_(8)
    action = torch.tensor([[2, 0]])
    rewards = [per_bar.step(action)[1] for _ in range(3)]
    _, reward, done = held.step_held(action, 3)
    assert not bool(done[0])
    torch.testing.assert_close(reward, torch.stack(rewards).sum(dim=0) / np.sqrt(3))
    for field in ("t", "equity", "pos", "entry_price", "time_in_pos", "max_pnl"):
        torch.testing.assert_close(getattr(held, field), getattr(per_bar, field))
    _, _, done = held.step_held(action, 3)
    assert bool(done[0])
    assert held.step_count.tolist() == [0]
    assert held.equity.tolist() == [1.0]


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
