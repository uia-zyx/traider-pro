from __future__ import annotations

import os

from traider.storage import artifacts


def test_disabled_without_endpoint(monkeypatch):
    monkeypatch.delenv("ARTIFACT_S3_ENDPOINT", raising=False)
    assert artifacts.enabled() is False
    out = artifacts.publish_note_torch(".")
    assert out["ok"] is False
    assert out["enabled"] is False


def test_enabled_with_endpoint(monkeypatch):
    monkeypatch.setenv("ARTIFACT_S3_ENDPOINT", "http://127.0.0.1:9000")
    assert artifacts.enabled() is True
