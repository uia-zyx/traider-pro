"""Existing HTTP job flow launching an installed SDK algorithm in its worker."""
import os
import time

from fastapi.testclient import TestClient

import traider.api.deps as deps
from traider.api.app import create_app


def test_installed_sdk_plugin_catalog_job_and_result(tmp_path, monkeypatch):
    site = tmp_path / "site"
    distribution = site / "sample_trainer-1.0.dist-info"
    distribution.mkdir(parents=True)
    (distribution / "METADATA").write_text("Name: sample-trainer\nVersion: 1.0\n", encoding="utf-8")
    (distribution / "entry_points.txt").write_text(
        "[traider.training]\nexample_check = sample_trainer:create\n", encoding="utf-8",
    )
    (site / "sample_trainer.py").write_text(
        'class Example:\n'
        '    id = "example_check"\n'
        '    title = "Example check"\n'
        '    def run(self, context):\n'
        '        (context.artifact_dir / "check.txt").write_text("complete")\n'
        '        return {"ok": True, "count": context.config["count"]}\n'
        'def create():\n'
        '    return Example()\n',
        encoding="utf-8",
    )
    search_path = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", str(site) + (os.pathsep + search_path if search_path else ""))
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setenv("TRAIDER_TRAINING_PLUGINS", "example_check")
    monkeypatch.setenv("API_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(deps, "_job_manager", None)
    client = TestClient(create_app())

    catalog = client.get("/api/training/algorithms").json()["algorithms"]
    assert {"id": "example_check", "title": "Example check", "builtin": False} in catalog
    assert any(item["id"] == "train_note_torch" and item["builtin"] for item in catalog)
    assert not any(item["id"] == "train_cross_sectional" for item in catalog)
    assert any(item["id"] == "train_portfolio_rl" and item["builtin"] for item in catalog)
    response = client.post("/api/jobs", json={"type": "train_sdk", "config": {
        "algorithm_id": "unregistered", "parameters": {},
    }})
    assert response.status_code == 404

    response = client.post("/api/jobs", json={"type": "train_sdk", "config": {
        "algorithm_id": "example_check", "parameters": {"count": 12}, "name": "  Мой прогон  ",
    }})
    assert response.status_code == 201
    job_id = response.json()["id"]
    assert response.json()["config"]["name"] == "Мой прогон"
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in {"completed", "failed", "stopped"}:
            break
        time.sleep(0.05)
    assert job["status"] == "completed", job.get("error")
    result = client.get(f"/api/jobs/{job_id}/result").json()
    assert result == {"ok": True, "count": 12, "training_algorithm": "example_check"}
    assert (tmp_path / "jobs" / job_id / "check.txt").read_text() == "complete"
    assert (tmp_path / "jobs" / job_id / "sdk-result.json").is_file()


def test_http_job_command_keeps_paths_in_managed_directories(tmp_path, monkeypatch):
    import pytest
    from traider.api.job_commands import build_job_command
    from traider.api.jobs import Job

    models = tmp_path / "models"
    models.mkdir()
    target = tmp_path / "outside"
    target.mkdir()
    (models / "linked").symlink_to(target, target_is_directory=True)
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    monkeypatch.setenv("CHECKPOINT_DIR", str(models))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs" / "traider"))
    blocked = (
        ("train_note_torch", {"experiment_dir": str(target)}),
        ("train_alpha_rank", {"rank_run_name": "../invalid"}),
        ("backtest_alpha", {"model": "linked/unmanaged.joblib"}),
        ("train_rl_sweep", {"out_dir": str(target)}),
    )
    for kind, config in blocked:
        with pytest.raises(ValueError):
            build_job_command(Job("job", kind, "queued", "", config=config), job_dir)

    command = build_job_command(
        Job("job", "backtest_alpha", "queued", "", config={"model": "alpha/rank.joblib"}), job_dir,
    )
    assert command[command.index("--model") + 1] == str(models / "alpha" / "rank.joblib")
