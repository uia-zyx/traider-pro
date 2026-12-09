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
    assert q["summary"]["score_basis"] == "blend"
    assert len(q["charts"]["fold_sharpes"]) == 2
    assert q["charts"]["fold_tags"] == ["2024-01", "2024-02"]
    # Blend Sharpe 1.62 → readiness in «сильная»
    assert q["readiness"]["score"] >= 75
    assert q["readiness"]["label"] == "сильная"
    assert q["board"][0]["id"] == "fold-1"
    assert q["model_path"] and q["model_path"].endswith("alpha_rank_v3_vol.joblib")
