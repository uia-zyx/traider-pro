from __future__ import annotations

import json

import pandas as pd
import pytest

from traider.alpha import panel_v4
from traider.backtest import alpha_e2e
from traider.cli import main


@pytest.fixture
def dated_model(monkeypatch):
    bundle = {
        "meta": {
            "validation_protocol": "expanding_label_end_v1",
            "train_label_end": "2025-03-15",
            "holdout_cut": "2025-03-16",
            "tickers": ["AAA", "BBB"],
        },
    }
    panel = pd.concat(
        [
            pd.DataFrame(
                {"ticker": ticker, "score": score},
                index=pd.date_range("2025-01-01", "2025-08-31", freq="D"),
            )
            for ticker, score in (("AAA", 0.6), ("BBB", 0.4))
        ]
    ).sort_index()
    monkeypatch.setattr(alpha_e2e, "_load_bundle", lambda _: bundle)
    monkeypatch.setattr(alpha_e2e, "_build_scored_panel", lambda *args, **kwargs: panel)
    return bundle


def test_sweep_uses_disjoint_model_oos_dates_and_carries_execution_config(
    dated_model, monkeypatch, tmp_path
):
    runs = []

    def backtest(frames, scores, *, tickers, engine, reserve_exit_cost, **kwargs):
        bounds = frames["AAA"].index
        runs.append((bounds.min(), bounds.max(), "out_dir" in kwargs))
        assert not engine.allow_short
        assert engine.overnight_short_rate == 0.15
        assert reserve_exit_cost
        return {
            "ret": 0.01,
            "sharpe": 1.0,
            "max_dd": -0.02,
            "n_trades": 10,
            "n_days": len(bounds),
            "tickers": tickers,
            "equity_path": [1_000_000.0, 1_010_000.0],
            "equity_times": [int(bounds[0].timestamp()), int(bounds[-1].timestamp())],
        }

    monkeypatch.setattr(alpha_e2e, "backtest_alpha_portfolio", backtest)
    metrics = alpha_e2e.run_alpha_e2e_holdout(
        "alpha.joblib", tmp_path, ["AAA", "BBB"], holdout_months=3,
        sweep=True, out_dir=tmp_path / "run",
        engine_kwargs={"allow_short": False, "overnight_short_rate": 0.15},
    )
    assert runs[-1][2]
    assert all(lo >= pd.Timestamp("2025-03-16") and hi < runs[-1][0] for lo, hi, _ in runs[:-1])
    assert metrics["evaluation_scope"] == "model_out_of_sample"
    assert metrics["universe_matches_training"] is True


def test_sweep_rejects_legacy_model_with_unknown_train_end(dated_model, tmp_path):
    dated_model["meta"] = {}
    with pytest.raises(RuntimeError, match="verified alpha model"):
        alpha_e2e.run_alpha_e2e_holdout(
            "alpha.joblib", tmp_path, ["AAA", "BBB"], holdout_months=3,
            sweep=True, out_dir=tmp_path / "run",
        )


def test_cli_explicit_symbols_override_screening(monkeypatch, tmp_path):
    seen = []

    def build(ticker, *args, **kwargs):
        seen.append(ticker)
        return pd.DataFrame({"close": [100.0]})

    monkeypatch.setattr(panel_v4, "build_or_load_ticker_features", build)
    config = tmp_path / "selected.json"
    config.write_text(json.dumps({"tickers": [" lkoh ", "GAZP", "LKOH"], "universe_from_screen": True}))
    main(["build-features", "-c", str(config)])
    assert seen == ["LKOH", "GAZP"]
