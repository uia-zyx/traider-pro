from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from traider.api.app import create_app
from traider.broker.bcs import get_live_session


@pytest.fixture()
def client(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TRAIDER_SECRETS_FILE", str(tmp_path / "secrets.json"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("API_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.delenv("BCS_REFRESH_TOKEN", raising=False)
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    import traider.api.deps as deps
    import traider.broker.bcs.session as sess_mod

    deps._job_manager = None
    sess_mod._SESSION = None
    app = create_app()
    return TestClient(app)


def test_admin_overview(client: TestClient):
    r = client.get("/api/admin/overview")
    assert r.status_code == 200
    body = r.json()
    assert "secrets" in body
    assert "hardware" in body
    assert "paths" in body
    keys = {s["key"] for s in body["secrets"]}
    assert "BCS_REFRESH_TOKEN" in keys


def test_admin_save_secret(client: TestClient):
    r = client.put(
        "/api/admin/secrets",
        json={"values": {"BCS_CLIENT_ID": "trade-api-read"}},
    )
    assert r.status_code == 200
    assert r.json()["ok"] is True
    overview = client.get("/api/admin/overview").json()
    row = next(s for s in overview["secrets"] if s["key"] == "BCS_CLIENT_ID")
    assert row["set"] is True


def test_live_virtual_connect_and_order(client: TestClient):
    r = client.post(
        "/api/live/connect",
        json={
            "trading_mode": "virtual",
            "virtual_cash": 500_000,
            "watch_tickers": ["SBER"],
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["trading_mode"] == "virtual"
    assert body["connected"] is True

    # без стакана — явная цена
    order = client.post(
        "/api/live/orders",
        json={"ticker": "SBER", "side": "buy", "quantity": 2, "price": 100.0},
    )
    assert order.status_code == 200, order.text
    assert order.json()["source"] == "virtual"

    pos = client.get("/api/live/positions").json()
    assert any(p["ticker"] == "SBER" for p in pos)

    st = client.get("/api/live/status").json()
    assert st["virtual"]["cash"] < 500_000

    closed = client.post("/api/live/close", json={"ticker": "SBER", "price": 100.0})
    assert closed.status_code == 200, closed.text
    assert not any(p["ticker"] == "SBER" for p in client.get("/api/live/positions").json())

    reset = client.post("/api/live/virtual/reset", json={"cash": 400_000})
    assert reset.status_code == 200
    assert reset.json()["virtual"]["cash"] == 400_000

    client.post("/api/live/disconnect")
    assert get_live_session().connected is False


def test_live_connect_preserves_watch_list_and_empty_selection(client: TestClient):
    tickers = [f"TEST{i:02}" for i in range(23)]
    body = {"trading_mode": "virtual", "virtual_cash": 123_456, "watch_tickers": tickers}
    result = client.post("/api/live/connect", json=body)
    assert result.status_code == 200 and result.json()["watch_tickers"] == tickers
    assert result.json()["virtual"]["cash"] == 123_456
    result = client.post("/api/live/connect", json={**body, "watch_tickers": []})
    assert result.status_code == 200 and result.json()["watch_tickers"] == []


def test_live_real_requires_token(client: TestClient):
    r = client.post("/api/live/connect", json={"trading_mode": "real"})
    assert r.status_code == 400


def test_fetch_rejects_bad_ticker(client: TestClient):
    r = client.post("/api/data/fetch", json={"tickers": ["???"], "source": "moex"})
    assert r.status_code == 200
    assert r.json()["results"][0]["ok"] is False
