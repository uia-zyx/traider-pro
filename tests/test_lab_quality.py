from __future__ import annotations

import json
from pathlib import Path

import pytest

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
    assert q["architecture"] == "rank_alpha_z_sigma"
    assert q["summary"]["n_folds"] == 2
    assert q["summary"]["blend_sharpe"] == 1.62
    assert q["summary"]["blend_criterion"] is True
    assert q["summary"]["blend_scope"] == "legacy_research"
    assert q["summary"]["score_basis"] == "legacy_research"
    assert q["summary"]["target_status"] == "unverified"
    assert len(q["charts"]["fold_sharpes"]) == 2
    assert q["charts"]["fold_tags"] == ["2024-01", "2024-02"]
    assert q["readiness"]["score"] < 55
    assert q["board"][0]["id"] == "fold-1"
    assert q["model_path"] and q["model_path"].endswith("alpha_rank_v3_vol.joblib")


@pytest.fixture
def protocol_report():
    dates = ["2024-12-01", "2025-01-01", "2025-02-01", "2025-03-01", "2025-04-01"]
    return {
        "pooled_oos_sharpe": 5.4,
        "mean_sharpe": 19.0,
        "n_oos_days": 60,
        "n_oos_trades": 36,
        "n_valid_folds": 3,
        "n_folds": 3,
        "protocol": {
            "version": "nested_label_end_v1",
            "model_fit": "past_observable_labels_only",
            "allocation_selection": "validation_net_sharpe_minus_twice_drawdown",
            "test_folds": "non_overlapping",
            "execution": "next_open_previous_completed_bar_liquidity",
            "terminal_cost": "reserved_on_final_open_positions",
            "sharpe_frequency": "daily",
            "sharpe_periods_per_year": 252,
            "risk_free_rate": 0.0,
        },
        "folds": [
            {
                "fold": i,
                "train_start": "2023-01-01",
                "train_end": dates[i],
                "val_start": dates[i],
                "val_end": dates[i + 1],
                "test_start": dates[i + 1],
                "test_end": dates[i + 2],
                "horizon_fits": [{"horizon": 54, "n_train": 2_000, "train_label_end": "2024-11-29"}],
                "ret": 0.03,
                "sharpe": 5.4,
                "max_dd": -0.02,
                "test_rank_ic": 0.04,
                "n_days": 20,
                "n_trades": 12,
            }
            for i in range(3)
        ],
    }


def _save_report(logs: Path, report: dict, filename: str = "latest.json") -> dict:
    path = logs / "nested_wf_rank" / filename
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report), encoding="utf-8")
    return load_lab_quality(log_root=logs, checkpoint_dir=logs)


def test_target_reads_pooled_oos_and_requires_coverage(tmp_path, protocol_report):
    report = protocol_report
    report["n_oos_days"] = 59
    report["folds"][0]["n_days"] = 19
    quality = _save_report(tmp_path, report)
    assert quality["summary"]["target_status"] == "unverified"
    assert quality["summary"]["oos_sharpe"] == 5.4
    assert quality["readiness"]["score"] == 0

    report["n_oos_days"] = 60
    report["folds"][0]["n_days"] = 20
    assert _save_report(tmp_path, report)["summary"]["target_status"] == "reached"
    report["pooled_oos_sharpe"] = 4.9
    assert _save_report(tmp_path, report)["summary"]["target_status"] == "below"


@pytest.mark.parametrize("defect", ["wrong_execution", "overlap", "future_label", "coverage_mismatch", "legacy"])
def test_target_rejects_bad_evidence(tmp_path, protocol_report, defect):
    report = protocol_report
    if defect == "wrong_execution":
        report["protocol"]["execution"] = "same_close"
    elif defect == "overlap":
        report["folds"][0]["test_end"] = "2025-02-02"
    elif defect == "future_label":
        report["folds"][0]["horizon_fits"][0]["train_label_end"] = report["folds"][0]["val_start"]
    elif defect == "coverage_mismatch":
        report["n_oos_trades"] = 37
    elif defect == "legacy":
        report.pop("protocol")
    report["trailing_year"] = {"ret": 6.0, "max_dd": 0.0}
    summary = _save_report(tmp_path, report)["summary"]
    assert summary["oos_sharpe"] is None
    assert summary["trailing_year"] is None
    assert summary["target_status"] == "unverified"


def test_stale_fallback_never_certifies_target_or_shifts_chart_labels(tmp_path, protocol_report):
    protocol_report["folds"][1]["test_rank_ic"] = None
    quality = _save_report(tmp_path, protocol_report, "full.json")
    assert quality["summary"]["oos_sharpe"] is None
    assert quality["summary"]["target_status"] == "unverified"
    assert quality["charts"]["fold_tags"] == ["2025-01", "2025-03"]
    assert len(quality["charts"]["fold_times"]) == len(quality["charts"]["fold_sharpes"]) == 2
