from __future__ import annotations


def test_simulate_auto_alpha(tmp_path, monkeypatch):
    from traider.live import auto_sim
    from traider.live import auto_leverage

    def fake_alpha(model, tickers, *, lookback_days):
        import pandas as pd

        idx = pd.date_range("2026-06-01", periods=24, freq="h", tz="UTC")
        frames = {}
        scores = {}
        for i, t in enumerate(tickers):
            close = 100.0 + i
            frames[t] = pd.DataFrame(
                {
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": close,
                    "volume": 1000.0,
                },
                index=idx,
            )
            scores[t] = pd.Series(0.9, index=idx)
            scores[t].iloc[0] = 0.3 + i / 10
        return frames, scores, str(model)

    monkeypatch.setattr(auto_sim, "_score_alpha", fake_alpha)
    monkeypatch.setattr(auto_sim, "_sims_root", lambda: tmp_path / "sims")
    monkeypatch.setattr(
        auto_sim,
        "_merge_signal_portfolio",
        lambda signal, cfg: {
            "signal": "alpha",
            "weight_mode": "topk",
            "topk_long": 2,
            "topk_short": 2,
            "rebalance_every": 5,
            "leverage": 1.0,
            **(cfg or {}),
        },
    )
    monkeypatch.setattr(
        auto_sim,
        "backtest_alpha_portfolio",
        lambda *a, **k: {
            "ret": 0.01,
            "sharpe": 0.5,
            "max_dd": -0.02,
            "n_trades": 2,
            "n_bars": 24,
        },
    )

    out = auto_sim.simulate_auto(
        date_from="2026-06-01",
        date_to="2026-06-02",
        signal="alpha",
        model="checkpoints/alpha/dummy.joblib",
        tickers=["SBER", "GAZP", "LKOH"],
        portfolio_cfg={"leverage": 2.0},
    )
    assert out["ok"] is True
    assert out["metrics"]["signal"] == "alpha"
    assert out["metrics"]["ret"] == 0.01

    def pick(scores, **kwargs):
        assert scores == [0.3, 0.4, 0.5]
        return {"leverage": 2.0}

    monkeypatch.setattr(auto_leverage, "pick_auto_leverage", pick)
    auto = auto_sim.simulate_auto(
        date_from="2026-06-01",
        date_to="2026-06-02",
        model="checkpoints/alpha/dummy.joblib",
        tickers=["SBER", "GAZP", "LKOH"],
        portfolio_cfg={"auto_leverage": True},
    )
    assert auto["metrics"]["leverage_info"]["leverage"] == 2.0
    assert auto["metrics"]["evaluation_scope"] == "user_selected_window"
