import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from traider.api import deps
from traider.api.app import create_app
from traider.live import auto


def _completed(root: Path, identifier: str, algorithm: str, artifact: str, name: str) -> Path:
    folder = root / identifier
    path = folder / artifact
    path.parent.mkdir(parents=True)
    path.write_bytes(b"fixture")
    (folder / "job.json").write_text(json.dumps({
        "id": identifier, "type": "train_sdk", "status": "completed",
        "created_at": "2026-12-08T10:00:00+00:00", "finished_at": "2026-12-08T11:00:01+00:00",
        "config": {"algorithm_id": algorithm, "name": name},
    }))
    (folder / "result.json").write_text(json.dumps({
        "tickers": ["SBER", "GAZP"], "holdout": {"ret": -0.02, "sharpe": -0.2},
        "status": "rejected",
    }))
    return path


def test_catalog_exposes_names_and_completion_and_never_switches_checkpoints(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    models = tmp_path / "models"
    selected_note = _completed(jobs, "note-a", "train_note_torch", "note_torch/best.pt", "Мой Note")
    _completed(jobs, "note-b", "train_note_torch", "note_torch/best.pt", "Другой Note")
    _completed(jobs, "joint-rl", "train_portfolio_rl", "portfolio-rl.pt", "Общий портфель")
    alpha = models / "alpha" / "test.joblib"
    alpha.parent.mkdir(parents=True)
    alpha.write_bytes(b"fixture")
    outside = tmp_path / "outside.joblib"
    outside.write_bytes(b"fixture")
    (alpha.parent / "escape.joblib").symlink_to(outside)
    monkeypatch.setenv("API_JOBS_DIR", str(jobs))
    monkeypatch.setenv("CHECKPOINT_DIR", str(models))
    monkeypatch.setattr(deps, "_job_manager", None)
    calls = []

    def score(**kwargs):
        calls.append(kwargs)
        return {"ok": True, "model_path": str(kwargs["model_path"]), "rows": []}

    monkeypatch.setattr(auto, "get_auto_engine", lambda: SimpleNamespace(score=score, propose=score, start=score))
    client = TestClient(create_app())

    catalog = {entry["id"]: entry for entry in client.get("/api/models/catalog").json()}
    assert catalog["job:note-a"]["name"] == "Мой Note"
    assert catalog["job:note-a"]["finished_at"] == "2026-12-08T11:00:01+00:00"
    assert catalog["job:joint-rl"]["status"] == "rejected"
    assert catalog["job:note-a"]["capabilities"] == {
        "manual": True, "signal": True, "auto": False, "real_auto": False,
    }
    assert catalog["alpha/test.joblib"]["capabilities"]["auto"]
    assert "alpha/escape.joblib" not in catalog

    result = client.post("/api/models/catalog/score", json={"id": "job:note-a"}).json()
    assert result == {"ok": True, "rows": [], "model": "job:note-a"}
    assert calls[-1]["model_path"] == selected_note
    assert calls[-1]["signal"] == "note_torch"

    response = client.post("/api/live/auto/propose", json={"model_id": "alpha/test.joblib"})
    assert response.status_code == 200
    assert calls[-1]["model_path"] == str(alpha)
    assert client.post("/api/live/auto/start", json={
        "model_id": "alpha/test.joblib", "allow_real": True, "dry_run": False,
    }).status_code == 409
    assert client.post("/api/live/auto/start", json={"model_id": "job:note-a"}).status_code == 409
    assert client.post("/api/models/catalog/score", json={"id": "alpha/escape.joblib"}).status_code == 404
    assert client.post("/api/models/catalog/score", json={"id": "job:absent"}).status_code == 404
    assert len(calls) == 2
