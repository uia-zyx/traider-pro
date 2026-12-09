from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from traider.sdk import (
    TrainingContext,
    TrainingPipeline,
    TrainingRegistry,
    TrainingRequest,
    TrainingResult,
)


class DemoTrainer:
    id = "demo"
    title = "Demo training"

    def run(self, context: TrainingContext) -> dict:
        assert context.checkpoint_dir.is_dir()
        assert context.artifact_dir.is_dir()
        manifest = context.artifact_dir / "manifest.json"
        manifest.write_text(json.dumps({"ticker": context.config["ticker"]}), encoding="utf-8")
        return {
            "model_path": context.checkpoint_dir / "demo.joblib",
            "metrics": {"count": np.int64(5), "series": np.array([0.0, np.nan, np.inf])},
            "created_at": datetime(2026, 12, 9, tzinfo=timezone.utc),
        }


def test_dispatch_with_explicit_workspace_and_safe_result(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = {"ticker": "LKOH"}
    context = TrainingContext(config, "data", "checkpoints", "artifacts")
    config["ticker"] = "SBER"
    pipeline = TrainingPipeline([DemoTrainer()])

    assert pipeline.catalog() == [{"id": "demo", "title": "Demo training"}]
    assert not context.artifact_dir.exists()
    result = pipeline.run(TrainingRequest("demo", context))

    assert result.ok
    assert json.loads((context.artifact_dir / "manifest.json").read_text())["ticker"] == "LKOH"
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False)) == {
        "algorithm_id": "demo",
        "ok": True,
        "payload": {
            "model_path": str(tmp_path / "checkpoints" / "demo.joblib"),
            "metrics": {"count": 5, "series": [0.0, None, None]},
            "created_at": "2026-12-09T00:00:00+00:00",
        },
    }


def test_registry_rejects_duplicate_and_unknown_ids_before_creating_workspace(tmp_path):
    registry = TrainingRegistry([DemoTrainer()])
    with pytest.raises(ValueError, match="duplicate training algorithm ID: demo"):
        registry.register(DemoTrainer())

    context = TrainingContext({}, tmp_path / "data", tmp_path / "model", tmp_path / "artifacts")
    pipeline = TrainingPipeline(registry)
    with pytest.raises(ValueError, match="unknown training algorithm: missing"):
        pipeline.run("missing", context)
    assert not context.artifact_dir.exists()


def test_reports_explicit_failure_and_rejects_unserializable_values(tmp_path):
    class FailedTrainer(DemoTrainer):
        def run(self, context: TrainingContext) -> dict:
            return {"ok": np.bool_(False), "error": "Insufficient history"}

    result = TrainingPipeline([FailedTrainer()]).run(
        "demo", TrainingContext({}, tmp_path, tmp_path / "model", tmp_path / "artifacts")
    )
    assert result.to_dict() == {
        "algorithm_id": "demo",
        "ok": False,
        "payload": {"ok": False, "error": "Insufficient history"},
    }

    with pytest.raises(TypeError, match="'ok' must be a boolean"):
        TrainingResult("demo", {"ok": "false"})
    with pytest.raises(TypeError, match="unsupported training result value: object"):
        TrainingResult("demo", {"invalid": object()})
    with pytest.raises(TypeError, match="require string keys"):
        TrainingResult("demo", {"invalid": {1: Path("example")}})
