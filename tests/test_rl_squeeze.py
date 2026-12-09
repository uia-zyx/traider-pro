from __future__ import annotations

import json
from pathlib import Path

from traider.live import rl_squeeze


def test_squeeze_no_rl(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path))
    out = rl_squeeze.squeeze_summary()
    assert out["ok"] is False
    assert out["best"] is None


def test_squeeze_from_leaderboard(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path))
    rl = tmp_path / "rl"
    rl.mkdir()
    (tmp_path / "alpha").mkdir()
    (tmp_path / "alpha" / "a.joblib").write_bytes(b"x")
    best = {
        "run_id": "r1",
        "ticker": "SBER",
        "agent": "ppo",
        "policy": str(rl / "sber.zip"),
        "sharpe": 1.2,
        "ret": 0.3,
        "max_dd": -0.08,
    }
    lb = {"ok": True, "models": [best], "best": best, "n_models": 1, "portfolio": {"ok": True, "ret": 0.2}}
    (rl / "leaderboard.json").write_text(json.dumps(lb), encoding="utf-8")
    (rl / "sber.zip").write_bytes(b"zip")

    out = rl_squeeze.squeeze_summary()
    assert out["ok"] is True
    assert out["best"]["run_id"] == "r1"
    assert Path(out["best_path"]).exists()
    assert Path(out["recipe_path"]).exists()
    recipe = json.loads(Path(out["recipe_path"]).read_text(encoding="utf-8"))
    assert {a["id"] for a in recipe["algorithms"]} == {"alpha"}
    assert len(out["next_steps"]) >= 2


def test_failed_new_sweep_cannot_reuse_old_zip(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path))
    rl = tmp_path / "rl"
    rl.mkdir()
    (rl / "old.zip").write_bytes(b"zip")
    (rl / "leaderboard.json").write_text(json.dumps({
        "ok": False,
        "selection": "validation_only",
        "models": [],
    }), encoding="utf-8")
    assert rl_squeeze.resolve_best_rl() is None
