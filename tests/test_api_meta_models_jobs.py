"""API coverage for Lab wizard + trade model flows."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from traider.api.app import create_app
from traider.api.jobs import JobManager


@pytest.fixture()
def client(tmp_path: Path, monkeypatch):
    data = tmp_path / "data"
    ckpt = tmp_path / "ckpt"
    jobs = tmp_path / "jobs"
    data.mkdir()
    ckpt.mkdir()
    (ckpt / "rl").mkdir()
    monkeypatch.setenv("TRAIDER_SECRETS_FILE", str(tmp_path / "secrets.json"))
    monkeypatch.setenv("DATA_DIR", str(data))
    monkeypatch.setenv("CHECKPOINT_DIR", str(ckpt))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("API_JOBS_DIR", str(jobs))
    monkeypatch.delenv("BCS_REFRESH_TOKEN", raising=False)
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)

    import traider.api.deps as deps
    import traider.broker.bcs.session as sess_mod

    deps._job_manager = None
    sess_mod._SESSION = None

    (ckpt / "rl" / "sber_ppo_bal_demo.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 20)
    (ckpt / "alpha_demo.joblib").write_bytes(b"joblib-bytes")
    (ckpt / "alpha_demo.meta.json").write_text(
        json.dumps({"tickers": ["SBER", "LKOH"], "run_name": "alpha_demo"}),
        encoding="utf-8",
    )
    (ckpt / "rl" / "leaderboard.json").write_text(
        json.dumps({"ok": True, "models": [], "best": None, "portfolio": {"ret": 0.1}}),
        encoding="utf-8",
    )

    pq = data / "moex_universe_backup" / "parquet"
    pq.mkdir(parents=True)
    pd.DataFrame(
        {
            "begin": pd.date_range("2024-01-01", periods=5, freq="h"),
            "open": 1.0,
            "high": 1.1,
            "low": 0.9,
            "close": 1.05,
            "volume": 1000,
        }
    ).to_parquet(pq / "SBER_10m.parquet")

    # Never spawn real CLI jobs in unit tests.
    monkeypatch.setattr(JobManager, "_run", lambda self, job_id: None)

    return TestClient(create_app())


def test_meta_rl_default_shape(client: TestClient):
    r = client.get("/api/meta/rl-default")
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body, dict)
    assert "tickers" in body or "ticker" in body
    if body.get("lookback_days") is not None:
        assert int(body["lookback_days"]) >= 60
    if body.get("interval_minutes") is not None:
        assert int(body["interval_minutes"]) >= 1


def test_models_kind_filter(client: TestClient):
    all_m = client.get("/api/models").json()
    assert isinstance(all_m, list)
    kinds = {m.get("kind") for m in all_m}
    assert "rl" in kinds
    assert "alpha" in kinds

    rl = client.get("/api/models?kind=rl").json()
    assert rl and all(m.get("kind") == "rl" for m in rl)

    alpha = client.get("/api/models?kind=alpha").json()
    assert alpha and all(m.get("kind") == "alpha" for m in alpha)
    assert any("SBER" in (m.get("tickers") or []) for m in alpha)


def test_rl_leaderboard_endpoint(client: TestClient):
    r = client.get("/api/models/rl/leaderboard")
    assert r.status_code == 200
    body = r.json()
    assert body.get("ok") is True
    assert "portfolio" in body


def test_data_tickers_lists_local(client: TestClient):
    r = client.get("/api/data/tickers")
    assert r.status_code == 200
    rows = r.json()
    assert isinstance(rows, list)
    tickers = {str(x.get("ticker", "")).upper() for x in rows}
    assert "SBER" in tickers
    sber = next(x for x in rows if x["ticker"] == "SBER")
    assert sber.get("source") == "backup"
    assert sber.get("rows") == 5


def test_jobs_reject_retired_training(client: TestClient):
    archived_sdk = client.post("/api/jobs", json={
        "type": "train_sdk", "config": {"algorithm_id": "train_cross_sectional", "parameters": {}},
    })
    assert archived_sdk.status_code == 410, archived_sdk.text
    for algorithm in ("train_alpha", "train_alpha_rank", "nested_wf_rank", "train_rl", "train_rl_sweep", "train_note_torch"):
        response = client.post("/api/jobs", json={"type": algorithm, "config": {}})
        assert response.status_code == 410, response.text
        response = client.post("/api/jobs", json={
            "type": "train_sdk", "config": {"algorithm_id": algorithm, "parameters": {}},
        })
        if algorithm == "train_note_torch":
            assert response.status_code == 422, response.text  # SDK route needs explicit equities.
        else:
            assert response.status_code == 410, response.text


def test_jobs_accept_named_note_training_with_holdout(client: TestClient, monkeypatch):
    from traider.api import deps
    from traider.api.jobs import Job

    def capture(kind, config):
        return Job("test-note", kind, "queued", "2026-12-09T12:00:00+00:00", config=config)

    monkeypatch.setattr(deps.get_job_manager(), "create", capture)
    base = {"algorithm_id": "train_note_torch", "parameters": {"tickers": ["SBER", "GAZP"]}}
    response = client.post("/api/jobs", json={"type": "train_sdk", "config": {**base, "name": "  Note · тест  "}})
    assert response.status_code == 201, response.text
    assert response.json()["config"]["name"] == "Note · тест"
    assert response.json()["config"]["parameters"]["holdout_months"] == 12
    response = client.post("/api/jobs", json={"type": "train_sdk", "config": {**base, "name": "строка\nстрока"}})
    assert response.status_code == 422


def test_jobs_busy_returns_409(client: TestClient, monkeypatch):
    from traider.api import deps

    mgr = deps.get_job_manager()

    def _busy(*_a, **_k):
        raise RuntimeError("busy")

    monkeypatch.setattr(mgr, "create", _busy)
    r = client.post(
        "/api/jobs",
        json={"type": "train_sdk", "config": {"algorithm_id": "train_portfolio_rl", "parameters": {}}},
    )
    assert r.status_code == 409


def test_live_auto_propose_no_crash(client: TestClient):
    client.post(
        "/api/live/connect",
        json={"trading_mode": "virtual", "virtual_cash": 100_000, "watch_tickers": ["SBER"]},
    )
    r = client.post("/api/live/auto/propose", json={"tickers": ["SBER"]})
    assert r.status_code in {200, 400, 404, 422}


def test_model_metrics_only_use_matching_backtest(client: TestClient, tmp_path: Path):
    logs = tmp_path / "sims"
    for folder, model, sharpe in (
        ("a", tmp_path / "ckpt" / "alpha_demo.joblib", 0.5),
        ("b", tmp_path / "ckpt" / "unrelated.joblib", 9.0),
    ):
        out = logs / folder
        out.mkdir(parents=True)
        (out / "e2e_metrics.json").write_text(json.dumps({
            "model_path": str(model), "sharpe": sharpe,
        }), encoding="utf-8")
    response = client.get("/api/models/by-id/metrics", params={"id": "alpha_demo.joblib"})
    assert response.status_code == 200
    assert response.json()["metrics"]["e2e"]["sharpe"] == 0.5


def test_rl_portfolio_equity_follows_current_leaderboard(client: TestClient, tmp_path: Path):
    rl = tmp_path / "ckpt" / "rl"
    run = rl / "portfolio_001"
    run.mkdir()
    pd.DataFrame({"time": range(1000, 1151), "equity": list(range(151))}).to_parquet(
        run / "equity.parquet"
    )
    leaderboard = rl / "leaderboard.json"
    leaderboard.write_text(json.dumps({"portfolio": {"out_dir": str(run)}}), encoding="utf-8")
    response = client.get("/api/models/rl/portfolio/equity?limit=100")
    assert response.status_code == 200
    series = response.json()
    assert series["n"] == 100
    assert series["time"][0] == 1000 and series["time"][-1] == 1150

    leaderboard.write_text(json.dumps({"portfolio": {"out_dir": str(tmp_path)}}), encoding="utf-8")
    assert client.get("/api/models/rl/portfolio/equity").status_code == 404


def test_note_holdout_curve_is_scoped_to_completed_job(client: TestClient, tmp_path: Path):
    from traider.api.deps import get_job_manager

    manager = get_job_manager()
    job = manager.create("train_note_torch", {})
    output = tmp_path / "jobs" / job.id / "note_torch"
    output.mkdir()
    pd.DataFrame({"time": range(1000, 1151), "equity": [1.01] * 151}).to_parquet(
        output / "holdout_equity.parquet"
    )
    endpoint = f"/api/jobs/{job.id}/holdout-equity?limit=100"
    assert client.get(endpoint).status_code == 404

    job.status = "completed"
    result = client.get(endpoint).json()
    assert result["n"] == 100
    assert (result["time"][0], result["time"][-1]) == (1000, 1150)
    assert max(result["equity"]) == pytest.approx(1.01)

    job.type = "build_features"
    assert client.get(endpoint).status_code == 404
