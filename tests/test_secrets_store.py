from __future__ import annotations

from pathlib import Path

import traider.api.secrets_store as ss


def test_save_load_mask(tmp_path: Path, monkeypatch):
    path = tmp_path / "secrets.json"
    monkeypatch.setenv("TRAIDER_SECRETS_FILE", str(path))
    monkeypatch.delenv("BCS_REFRESH_TOKEN", raising=False)

    saved = ss.save_secrets({"BCS_REFRESH_TOKEN": "abcdefghijklmnop", "BCS_CLIENT_ID": "trade-api-write"})
    assert saved["BCS_REFRESH_TOKEN"].startswith("abcd")
    assert path.exists()

    assert ss.get_secret("BCS_REFRESH_TOKEN") == "abcdefghijklmnop"
    rows = ss.secrets_overview()
    bcs = next(r for r in rows if r["key"] == "BCS_REFRESH_TOKEN")
    assert bcs["set"] is True
    assert bcs["source"] == "file"
    assert bcs["masked"] and "…" in bcs["masked"]

    masked = ss.mask_secret("abcdefghijklmnop")
    assert masked.startswith("abcd")
    assert masked.endswith("mnop)") or "mnop" in masked
