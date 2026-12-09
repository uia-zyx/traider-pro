from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from traider.sdk import TrainingContext, TrainingPipeline
from traider.sdk.builtins import builtin_algorithms


def test_rank_builtin_routes_context_and_preserves_metrics(monkeypatch, tmp_path):
    from traider.alpha import train_rank

    calls = []

    def train(tickers, data_dir, out_dir, **kwargs):
        calls.append((tickers, data_dir, out_dir, kwargs))
        return SimpleNamespace(model_path=out_dir / "desk.joblib", metrics={"cv_rank_ic_mean": 0.1})

    monkeypatch.setattr(train_rank, "train_alpha_rank", train)
    ctx = TrainingContext(
        {"tickers": [" sber ", "LKOH", "SBER"], "rank_run_name": "desk", "holdout_months": 0},
        tmp_path / "data", tmp_path / "ckpt", tmp_path / "job",
    )
    result = TrainingPipeline(builtin_algorithms()).run("train_alpha_rank", ctx)
    tickers, data_dir, out_dir, cfg = calls[0]
    assert tickers == ["SBER", "LKOH"]
    assert data_dir == ctx.data_dir
    assert out_dir == ctx.checkpoint_dir / "alpha"
    assert cfg["holdout_months"] == 0
    assert cfg["run_name"] == "desk"
    assert result.payload["cv_rank_ic_mean"] == 0.1
    assert result.payload["model_path"] == str(out_dir / "desk.joblib")


def test_nested_builtin_preserves_fold_report_and_failure_status(monkeypatch, tmp_path):
    from traider.alpha import nested_wf_rank

    def run(tickers, data_dir, **cfg):
        assert tickers == ["SBER", "LKOH"]
        assert cfg["horizons"] == (12, 24)
        assert cfg["test_months"] == cfg["step_months"] == 2
        return {"n_valid_folds": 0, "folds": [{"error": "empty"}]}

    monkeypatch.setattr(nested_wf_rank, "run_nested_wf_rank", run)
    out = tmp_path / "legacy" / "run.json"
    ctx = TrainingContext(
        {"tickers": ["SBER", "LKOH"], "horizons": "12, 24", "test_months": 2, "out": str(out)},
        tmp_path / "data", tmp_path / "ckpt", tmp_path / "job",
    )
    result = TrainingPipeline(builtin_algorithms()).run("nested_wf_rank", ctx)
    assert not result.ok
    assert result.payload["folds"] == [{"error": "empty"}]
    assert json.loads(out.read_text())["folds"] == result.payload["folds"]
    assert (out.parent / "latest.json").read_text() == out.read_text()


def test_rl_builtin_uses_context_paths_and_propagates_sweep_failure(monkeypatch, tmp_path):
    pytest.importorskip("stable_baselines3")
    from traider.rl import sweep

    def run(cfg):
        assert cfg["data_dir"] == str(ctx.data_dir)
        assert cfg["out_dir"] == str(ctx.checkpoint_dir / "rl")
        assert cfg["tickers"] == ["SBER"]
        assert cfg["holdout_months"] == 12
        return {"ok": False, "error": "no complete trial", "models": []}

    monkeypatch.setattr(sweep, "run_sweep", run)
    ctx = TrainingContext(
        {"tickers": ["SBER"], "holdout_months": 12, "data_dir": "ignored"},
        tmp_path / "data", tmp_path / "ckpt", tmp_path / "job",
    )
    result = TrainingPipeline(builtin_algorithms()).run("train_rl_sweep", ctx)
    assert not result.ok
    assert result.payload["models"] == []
    assert ctx.config["data_dir"] == "ignored"


def test_note_builtin_merges_smoke_overrides_and_retains_artifact_path(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from traider.models.note import cli

    def run(cfg):
        assert cfg["data_dir"] == str(ctx.data_dir)
        assert cfg["tickers"] == ["SBER", "LKOH"]
        assert cfg["stage1"] == {"max_drawdown": 0.4, "total_updates": 3}
        assert cfg["stage2"]["total_updates"] == 2
        assert cfg["holdout_months"] == 12
        return {"holdout": {"sharpe": 0.5}}

    monkeypatch.setattr(cli, "load_config", lambda: {
        "stage1": {"max_drawdown": 0.4, "total_updates": 100},
        "stage2": {"total_updates": 500},
    })
    monkeypatch.setattr(cli, "run_training", run)
    ctx = TrainingContext(
        {"tickers": ["sber", "lkoH"], "holdout_months": 12, "smoke": True,
         "smoke_updates": 3, "smoke_updates2": 2},
        tmp_path / "data", tmp_path / "ckpt", tmp_path / "job",
    )
    result = TrainingPipeline(builtin_algorithms()).run("train_note_torch", ctx)
    runtime_config = ctx.artifact_dir / "note_torch" / "runtime-config.json"
    assert json.loads(runtime_config.read_text())["out_dir"] == str(runtime_config.parent)
    assert result.payload["holdout"] == {"sharpe": 0.5}


def test_rank_training_and_walk_forward_run_in_one_job(monkeypatch, tmp_path):
    from traider.alpha import nested_wf_rank, train_rank

    calls = []

    def fit(tickers, data_dir, out_dir, **kwargs):
        calls.append(("fit", tickers))
        return SimpleNamespace(model_path=out_dir / "model.joblib", metrics={})

    def evaluate(tickers, data_dir, **kwargs):
        calls.append(("evaluate", tickers))
        return {"n_valid_folds": 1, "folds": [{"sharpe": 1.2}]}

    monkeypatch.setattr(train_rank, "train_alpha_rank", fit)
    monkeypatch.setattr(nested_wf_rank, "run_nested_wf_rank", evaluate)
    ctx = TrainingContext({"tickers": ["SBER", "LKOH"], "walk_forward": True},
                          tmp_path / "input", tmp_path / "models", tmp_path / "job")
    report = TrainingPipeline(builtin_algorithms()).run("train_alpha_rank", ctx)
    assert report.ok
    assert calls == [("fit", ["SBER", "LKOH"]), ("evaluate", ["SBER", "LKOH"])]
    assert report.payload["walk_forward"]["folds"] == [{"sharpe": 1.2}]
    assert (ctx.artifact_dir / "latest.json").is_file()
