from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from traider.backtest import alpha_e2e
from traider.research import cycle_all
from traider.research.frontier_bench import _meta_from_forward
from traider.research.mom_residual import mom_residual_from_frames


def test_meta_uses_only_returns_already_matured():
    close = 1.01 ** np.arange(60)
    scores = {"A": np.ones(len(close))}
    frame = {"A": pd.DataFrame({"close": close})}
    result = _meta_from_forward(frame, scores, ["A"], horizon=7)["A"]

    # The tenth observed hit corresponds to prediction i=9, known at bar 16.
    np.testing.assert_array_equal(result[:16], np.full(16, 0.5))
    assert result[16] == 1.0

    altered = close.copy()
    altered[36:] *= 0.1
    contaminated = _meta_from_forward({"A": pd.DataFrame({"close": altered})}, scores, ["A"], horizon=7)["A"]
    np.testing.assert_array_equal(result[:36], contaminated[:36])
    assert result[36] != contaminated[36]


def test_residual_momentum_leaves_no_position_before_history():
    index = pd.date_range("2024-01-01", periods=20, freq="D")
    a = pd.DataFrame({"close": 1.01 ** np.arange(20)}, index=index)
    b = pd.DataFrame({"close": 1.02 ** np.arange(15)}, index=index[5:])
    scores = mom_residual_from_frames({"A": a, "B": b}, ["A", "B"], win=4)
    np.testing.assert_array_equal(scores["A"][:9], np.full(9, 0.5))
    np.testing.assert_array_equal(scores["B"][:4], np.full(4, 0.5))
    assert scores["A"][9] < 0.5 < scores["B"][4]


def test_cycle_evaluates_only_the_tune_winner_on_holdout(monkeypatch, tmp_path):
    dates = pd.date_range("2024-03-01", "2024-09-01", freq="D")
    close = np.arange(len(dates)) + 100
    panel = pd.concat(
        [
            pd.DataFrame(
                {"ticker": ticker, "close": close, "high": close + 1, "low": close - 1, "score": score},
                index=dates,
            )
            for ticker, score in (("A", 0.4), ("B", 0.6))
        ]
    ).sort_index()
    monkeypatch.setattr(cycle_all, "_load_bundle", lambda *_: {})
    monkeypatch.setattr(cycle_all, "_build_scored_panel", lambda *_, **__: panel)
    monkeypatch.setattr(alpha_e2e, "_model_selection_boundary", lambda *_: pd.Timestamp("2024-03-01"))
    trials = [
        cycle_all.Trial("engine_topk", signal, {"k": i})
        for i, signal in enumerate(("alpha", "donchian", "rsi"), start=1)
    ]
    monkeypatch.setattr(cycle_all, "_trial_grid", lambda: iter(trials))
    calls = []

    def simulate(trial, frames, *_args, cost_multiplier=1.0):
        first_bar = frames["A"].index[0]
        calls.append((trial.signal, first_bar.month, cost_multiplier))
        return {
            "sharpe": trial.params["k"],
            "ret": 0.03,
            "max_dd": -0.02,
            "n_trades": 10,
            "n_days": len(frames["A"]),
            "fees_paid": 100.0,
        }

    monkeypatch.setattr(cycle_all, "_simulate", simulate)
    result = cycle_all.run_cycle(model_path="alpha.joblib", out_dir=tmp_path)
    assert result["selection"] == "tune_only"
    assert result["champion"]["signal"] == "rsi"
    assert result["champion"]["hold_days"] > 60
    assert "hold_sharpe" not in result["top20"][0]
    assert calls == [
        ("alpha", 3, 1.0), ("donchian", 3, 1.0), ("rsi", 3, 1.0),
        ("rsi", 6, 1.0), ("rsi", 6, 2.0), ("sma", 6, 1.0),
    ]


def test_cycle_rejects_unverified_model(monkeypatch, tmp_path):
    monkeypatch.setattr(cycle_all, "_load_bundle", lambda *_: {})
    with pytest.raises(RuntimeError, match="verified selection boundary"):
        cycle_all.run_cycle(model_path="alpha.joblib", out_dir=tmp_path)


def test_finrlx_enforces_long_only_and_position_cap():
    from traider.portfolio.finrlx_pipeline import FinRLXConfig, pipeline_weights

    scores = np.array([0.15, 0.35, 0.60, 0.92])
    volatility = np.array([0.01, 0.02, 0.02, 0.02])
    result = pipeline_weights(
        scores, volatility, cs_ret_ema=0.05,
        cfg=FinRLXConfig(topk_long=3, topk_short=0, max_name=0.20, use_meta=False),
    )
    assert np.all(result >= 0.0)
    assert np.max(result) == pytest.approx(0.20)
    assert result[0] == 0.0


def test_finrlx_meta_scales_down_exposure():
    from traider.portfolio.finrlx_pipeline import FinRLXConfig, pipeline_weights

    scores = np.array([0.1, 0.9])
    volatility = np.full(2, 0.02)
    cfg = FinRLXConfig(topk_long=4, topk_short=4, alloc="topk", use_meta=True, max_name=1.0)
    unscaled = pipeline_weights(scores, volatility, cs_ret_ema=0.05, cfg=cfg)
    meta = np.full(2, (1.0 + cfg.meta_enter_th) / 2.0)
    scaled = pipeline_weights(scores, volatility, cs_ret_ema=0.05, meta_proba=meta, cfg=cfg)
    assert unscaled[0] < 0 < unscaled[1]
    np.testing.assert_allclose(scaled, unscaled * 0.5)


def test_meta_uses_next_open_for_entry():
    close = 1.01 ** np.arange(60)
    data = {"A": pd.DataFrame({"open": close * 1.02, "close": close})}
    result = _meta_from_forward(data, {"A": np.ones(len(close))}, ["A"], horizon=1)["A"]
    assert result[-1] == 0.0
