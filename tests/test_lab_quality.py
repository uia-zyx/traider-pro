from __future__ import annotations

import json
from pathlib import Path

from traider.api.lab_quality import load_lab_quality, readiness_score


def test_readiness_high_when_wf_strong():
    r = readiness_score(mean_sharpe=1.5, frac_positive=0.7, mean_ic=0.06, n_folds=30)
    assert r["score"] >= 75
    assert r["label"] == "сильная"


def test_readiness_mid_when_volscale_level():
    r = readiness_score(mean_sharpe=0.95, frac_positive=0.6, mean_ic=0.05, n_folds=24)
    assert 55 <= r["score"] < 75
    assert r["label"] == "рабочая"


def test_readiness_low_when_empty():
    r = readiness_score(mean_sharpe=None, frac_positive=None, mean_ic=None, n_folds=None)
    assert r["score"] == 0
    assert r["label"] == "сырая"


def test_load_lab_quality_from_artifacts(tmp_path: Path, monkeypatch):
    logs = tmp_path / "logs"
    ckpt = tmp_path / "checkpoints"
    wf_dir = logs / "nested_wf_rank"
    alpha = ckpt / "alpha"
    wf_dir.mkdir(parents=True)
    alpha.mkdir(parents=True)

    monkeypatch.setenv("LOG_DIR", str(logs / "traider"))
    monkeypatch.setenv("CHECKPOINT_DIR", str(ckpt))

    folds = [
        {
            "fold": 1,
            "test_start": "2024-01-01",
            "test_end": "2024-01-31",
            "ret": 0.02,
            "sharpe": 1.1,
            "max_dd": -0.03,
            "test_rank_ic": 0.05,
            "n_trades": 12,
        },
        {
            "fold": 2,
            "test_start": "2024-02-01",
            "test_end": "2024-02-28",
            "ret": -0.01,
            "sharpe": -0.4,
            "max_dd": -0.05,
            "test_rank_ic": 0.02,
            "n_trades": 9,
        },
    ]
    (wf_dir / "latest.json").write_text(
        json.dumps(
            {
                "n_folds": 2,
                "mean_sharpe": 0.35,
                "mean_ret": 0.005,
                "median_ret": 0.005,
                "frac_positive": 0.5,
                "mean_test_rank_ic": 0.035,
                "criterion_sharpe_ge_1": False,
                "folds": folds,
                "params": {"horizon": 54},
            }
        ),
        encoding="utf-8",
    )
    (alpha / "alpha_rank_v3_vol.meta.json").write_text(
        json.dumps({"cv_rank_ic_mean": 0.048, "cv_rank_ics": [0.04, 0.05, 0.055], "holdout_rank_ic": 0.03}),
        encoding="utf-8",
    )
    (wf_dir / "blend_volscale_trend.json").write_text(
        json.dumps({"blend": {"mean_sharpe": 1.62}, "criterion_sharpe_ge_1": True}),
        encoding="utf-8",
    )

    q = load_lab_quality()
    assert q["architecture"] == "rank_alpha_z_sigma_blend"
    assert q["summary"]["n_folds"] == 2
    assert q["summary"]["blend_sharpe"] == 1.62
    assert q["summary"]["blend_criterion"] is True
    assert q["summary"]["score_basis"] == "alpha_wf"
    assert q["summary"]["target_status"] == "unverified"
    assert len(q["charts"]["fold_sharpes"]) == 2
    assert q["charts"]["fold_tags"] == ["2024-01", "2024-02"]
    assert q["readiness"]["score"] < 55
    assert q["board"][0]["id"] == "fold-1"
    assert q["model_path"] and q["model_path"].endswith("alpha_rank_v3_vol.joblib")


def test_target_reads_pooled_oos_and_requires_coverage(tmp_path):
    path = tmp_path / "nested_wf_rank" / "latest.json"
    path.parent.mkdir()
    report = {
        "pooled_oos_sharpe": 5.4, "mean_sharpe": 19.0, "n_oos_days": 59,
        "n_oos_trades": 38, "n_valid_folds": 3,
    }

    def summary():
        path.write_text(json.dumps(report), encoding="utf-8")
        return load_lab_quality(log_root=tmp_path, checkpoint_dir=tmp_path)["summary"]

    assert summary()["target_status"] == "unverified"
    report["n_oos_days"] = 60
    assert summary()["target_status"] == "reached"
    report["pooled_oos_sharpe"] = 4.9
    assert summary()["target_status"] == "below"
