"""Champion/challenger promotion for note_torch models."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from traider.ops.note_registry import (
    decide_promote,
    load_holdout_metrics,
    promote_note_run,
    register_note_run,
)


def test_decide_promote_better_sharpe_same_dd():
    champ = {"ret": 0.30, "sharpe": 1.0, "max_dd": -0.20}
    chall = {"ret": 0.35, "sharpe": 1.2, "max_dd": -0.19}
    d = decide_promote(champ, chall)
    assert d["promote"] is True
    assert d["reason"] == "improved"


def test_decide_promote_rejects_worse_dd():
    champ = {"ret": 0.40, "sharpe": 1.2, "max_dd": -0.18}
    chall = {"ret": 0.55, "sharpe": 1.0, "max_dd": -0.33}
    d = decide_promote(champ, chall)
    assert d["promote"] is False
    assert "drawdown" in d["reason"]


def test_decide_promote_rejects_flat_or_negative():
    champ = {"ret": 0.20, "sharpe": 0.8, "max_dd": -0.15}
    chall = {"ret": -0.05, "sharpe": 0.9, "max_dd": -0.10}
    d = decide_promote(champ, chall)
    assert d["promote"] is False


def test_load_holdout_metrics(tmp_path: Path):
    p = tmp_path / "result.json"
    p.write_text(
        json.dumps({"holdout": {"ret": 0.4, "sharpe": 1.1, "max_dd": -0.17, "n_trades": 20}}),
        encoding="utf-8",
    )
    m = load_holdout_metrics(p)
    assert m["ret"] == pytest.approx(0.4)
    assert m["sharpe"] == pytest.approx(1.1)


def test_register_and_promote_updates_best(tmp_path: Path):
    ckpt = tmp_path / "checkpoints" / "note_torch"
    ckpt.mkdir(parents=True)
    # champion (weaker)
    champ_pt = ckpt / "best.pt"
    champ_pt.write_bytes(b"champ")
    (ckpt / "result.json").write_text(
        json.dumps(
            {
                "holdout": {"ret": 0.20, "sharpe": 0.8, "max_dd": -0.22, "n_trades": 10},
                "tickers": ["A", "B"],
            }
        ),
        encoding="utf-8",
    )
    # challenger run dir
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "best.pt").write_bytes(b"challenger-better")
    (run / "result.json").write_text(
        json.dumps(
            {
                "holdout": {"ret": 0.41, "sharpe": 1.3, "max_dd": -0.18, "n_trades": 30},
                "tickers": ["A", "B"],
                "diagnosis": ["ok_edge_controlled"],
            }
        ),
        encoding="utf-8",
    )
    reg = register_note_run(run, registry_dir=ckpt / "registry")
    assert reg["run_id"]
    decision = promote_note_run(
        challenger_dir=run,
        champion_dir=ckpt,
        registry_dir=ckpt / "registry",
    )
    assert decision["promote"] is True
    assert champ_pt.read_bytes() == b"challenger-better"
    assert (ckpt / "result.json").exists()
    hist = json.loads((ckpt / "registry" / "leaderboard.json").read_text(encoding="utf-8"))
    assert hist["n_runs"] >= 1
    assert hist["champion"]["holdout"]["sharpe"] == pytest.approx(1.3)
