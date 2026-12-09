from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from traider.api.app import create_app
from traider.data import speculate_screen
from traider.data.runtime_state import LIQUID_UNIVERSE, PLATFORM_PREFS, SPECULATE_UNIVERSE, resolve_state_path


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    root = tmp_path / "app"
    configs = root / "configs"
    configs.mkdir(parents=True)
    data = tmp_path / "market"
    monkeypatch.setenv("APP_ROOT", str(root))
    monkeypatch.setenv("DATA_DIR", str(data))
    defaults = {
        PLATFORM_PREFS: {"watch_tickers": ["GAZP"], "trade_tickers": ["SBER", "GAZP"]},
        LIQUID_UNIVERSE: {"tickers": ["SBER", "GAZP"]},
        SPECULATE_UNIVERSE: {"tickers": ["SBER", "GAZP"]},
    }
    for name, value in defaults.items():
        (configs / name).write_text(json.dumps(value), encoding="utf-8")
    return TestClient(create_app()), configs, data


def test_prefs_reads_legacy_and_persists_explicit_empty_lists(runtime):
    client, configs, data = runtime
    data.mkdir()
    legacy = data / PLATFORM_PREFS
    legacy.write_text(json.dumps({"watch_tickers": ["MOEX"], "trade_tickers": ["SBER", "GAZP"]}))
    prefs = client.get("/api/prefs/platform")
    assert prefs.status_code == 200
    assert prefs.json()["watch_tickers"] == ["MOEX"]

    updated = client.put(
        "/api/prefs/platform", json={"watch_tickers": [], "trade_tickers": [], "default_signal": "note_torch"}
    )
    assert updated.status_code == 200
    assert updated.json()["default_signal"] == "alpha"
    assert client.get("/api/prefs/platform").json()["watch_tickers"] == []
    assert client.get("/api/prefs/platform").json()["trade_tickers"] == []
    assert resolve_state_path(PLATFORM_PREFS) == data / "state" / PLATFORM_PREFS
    assert json.loads(legacy.read_text())["watch_tickers"] == ["MOEX"]
    assert json.loads((configs / PLATFORM_PREFS).read_text())["watch_tickers"] == ["GAZP"]


def test_pipeline_scan_previews_and_apply_persists_selected_training_universe(runtime, monkeypatch):
    client, configs, data = runtime
    monkeypatch.setattr(
        speculate_screen, "screen_speculate", lambda *args, **kwargs: [
            {"ticker": "LKOH", "score": 0.9}, {"ticker": "MOEX", "score": 0.8},
            {"ticker": "NVTK", "score": 0.7},
        ]
    )

    screened = client.post("/api/pipeline/screen", json={"apply": False})
    assert screened.status_code == 200
    assert screened.json()["applied"] is False
    status = client.get("/api/pipeline/status").json()
    assert status["speculate"]["tickers"] == ["LKOH", "MOEX", "NVTK"]
    assert status["training_universe"]["tickers"] == ["SBER", "GAZP"]
    assert not (data / "state" / LIQUID_UNIVERSE).exists()

    applied = client.post(
        "/api/pipeline/apply", json={"tickers": [" lkoh ", "nvtK", "LKOH"], "also_watch": True}
    )
    assert applied.status_code == 200
    assert applied.json()["trade_tickers"] == ["LKOH", "NVTK"]
    status = client.get("/api/pipeline/status").json()
    assert status["speculate"]["tickers"] == ["LKOH", "MOEX", "NVTK"]
    assert status["training_universe"]["tickers"] == ["LKOH", "NVTK"]
    assert status["trade_tickers"] == status["training_universe"]["tickers"]
    assert resolve_state_path(LIQUID_UNIVERSE) == data / "state" / LIQUID_UNIVERSE
    assert json.loads((configs / SPECULATE_UNIVERSE).read_text())["tickers"] == ["SBER", "GAZP"]
    assert json.loads((configs / LIQUID_UNIVERSE).read_text())["tickers"] == ["SBER", "GAZP"]
