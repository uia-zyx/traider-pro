"""Aggregate training-quality metrics for the Lab UI."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from traider.api.job_results import read_job_json

TARGET_SHARPE_MIN = 5.0
TARGET_SHARPE_MAX = 10.0
MIN_OOS_DAYS = 60
MIN_OOS_TRADES = 20
MIN_OOS_FOLDS = 3
_PROTOCOL = {
    "version": "nested_label_end_v1",
    "model_fit": "past_observable_labels_only",
    "allocation_selection": "validation_net_sharpe_minus_twice_drawdown",
    "test_folds": "non_overlapping",
    "execution": "next_open_previous_completed_bar_liquidity",
    "terminal_cost": "reserved_on_final_open_positions",
    "sharpe_frequency": "daily",
    "sharpe_periods_per_year": 252,
    "risk_free_rate": 0.0,
}


def _finite(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return float(value) if math.isfinite(value) else None
        except OverflowError:
            return None
    return None


def _count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed
    except ValueError:
        return None


def _has_oos_evidence(report: dict[str, Any], folds: list[dict[str, Any]]) -> bool:
    protocol = report.get("protocol")
    if not isinstance(protocol, dict) or any(protocol.get(key) != value for key, value in _PROTOCOL.items()):
        return False
    if _count(report.get("n_folds")) != len(folds):
        return False

    previous_test_end = None
    n_days = n_trades = n_valid = 0
    for row in folds:
        if row.get("error"):
            continue
        if any(_finite(row.get(key)) is None for key in ("ret", "sharpe", "max_dd")):
            return False
        row_days = _count(row.get("n_days"))
        row_trades = _count(row.get("n_trades"))
        if not row_days or row_trades is None:
            return False

        boundaries = [_timestamp(row.get(key)) for key in (
            "train_start", "train_end", "val_start", "val_end", "test_start", "test_end",
        )]
        if any(ts is None for ts in boundaries):
            return False
        train_start, train_end, val_start, val_end, test_start, test_end = boundaries
        if not (train_start < train_end <= val_start < val_end <= test_start < test_end):
            return False
        if previous_test_end is not None and test_start < previous_test_end:
            return False
        fits = row.get("horizon_fits")
        if not isinstance(fits, list) or not fits:
            return False
        for fit in fits:
            end = _timestamp(fit.get("train_label_end")) if isinstance(fit, dict) else None
            if end is None or not train_start <= end < val_start or not _count(fit.get("n_train")):
                return False

        previous_test_end = test_end
        n_valid += 1
        n_days += row_days
        n_trades += row_trades

    return (
        n_valid > 0
        and n_valid == _count(report.get("n_valid_folds"))
        and n_days == _count(report.get("n_oos_days"))
        and n_trades == _count(report.get("n_oos_trades"))
    )


def _trailing_year(
    report: dict[str, Any], folds: list[dict[str, Any]], oos_days: int | None
) -> dict[str, Any] | None:
    year = report.get("trailing_year")
    if not isinstance(year, dict):
        return None
    start = _timestamp(year.get("start"))
    end = _timestamp(year.get("end"))
    days = _count(year.get("n_days"))
    ret = _finite(year.get("ret"))
    max_dd = _finite(year.get("max_dd"))
    if (
        start is None or end is None or not 364 <= (end - start).days <= 366
        or days is None or not 200 <= days <= (oos_days or 0)
        or ret is None or max_dd is None or max_dd > 0
    ):
        return None
    valid_folds = [fold for fold in folds if not fold.get("error")]
    first = _timestamp(valid_folds[0].get("test_start"))
    last = _timestamp(valid_folds[-1].get("test_end"))
    if first is None or last is None or start < first - timedelta(days=1) or end >= last:
        return None
    return {
        "start": start.date().isoformat(),
        "end": end.date().isoformat(),
        "n_days": days,
        "ret": ret,
        "max_dd": max_dd,
    }



def readiness_score(
    *,
    mean_sharpe: float | None,
    frac_positive: float | None,
    mean_ic: float | None,
    n_folds: int | None,
) -> dict[str, Any]:
    """0–100 score: how convincingly the model is trained (not peak ticker return)."""
    sh = float(mean_sharpe) if mean_sharpe is not None else 0.0
    fp = float(frac_positive) if frac_positive is not None else 0.0
    ic = float(mean_ic) if mean_ic is not None else 0.0
    nf = int(n_folds or 0)

    # Sharpe: 0 at 0, 50 at 1.0, 70 at 1.5+, clamp
    sharpe_pts = max(0.0, min(70.0, (sh / 1.0) * 50.0))
    # Consistency of months
    frac_pts = max(0.0, min(15.0, fp * 15.0))
    # IC signal strength (0.04 → ~8, 0.08 → 15)
    ic_pts = max(0.0, min(15.0, (ic / 0.08) * 15.0))
    # Sample size: 15 folds → full 10 pts
    fold_pts = max(0.0, min(10.0, (nf / 15.0) * 10.0))
    # Over-allocate then clamp — sharpe dominates
    total = sharpe_pts + frac_pts + ic_pts + fold_pts
    # Renormalize roughly to 100 (max ~110)
    score = int(round(max(0.0, min(100.0, total * (100.0 / 110.0)))))

    if score >= 75:
        label = "сильная"
        detail = "Walk-forward держит качество — можно копить paper."
    elif score >= 55:
        label = "рабочая"
        detail = "Есть сигнал на части проверенных периодов."
    elif score >= 35:
        label = "слабая"
        detail = "Модель учится, но преимущество нестабильно по месяцам."
    else:
        label = "сырая"
        detail = "Мало доказательств edge — не поднимайте плечо."

    return {
        "score": score,
        "label": label,
        "detail": detail,
        "parts": {
            "sharpe_pts": round(sharpe_pts, 1),
            "frac_pts": round(frac_pts, 1),
            "ic_pts": round(ic_pts, 1),
            "fold_pts": round(fold_pts, 1),
        },
    }


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return read_job_json(path)
    except (OSError, ValueError):
        return None


def load_lab_quality(
    *,
    log_root: Path | None = None,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    import os

    logs = Path(log_root or Path(os.environ.get("LOG_DIR", "logs/traider")).parent)
    ckpt = Path(checkpoint_dir or os.environ.get("CHECKPOINT_DIR", "checkpoints"))

    wf_candidates = [
        logs / "nested_wf_rank" / "latest.json",
        logs / "nested_wf_rank" / "full_volscale.json",
        logs / "nested_wf_rank" / "full.json",
    ]
    wf = None
    wf_path = None
    for p in wf_candidates:
        candidate = _load_json(p)
        if candidate is not None:
            wf = candidate
            wf_path = str(p)
            break

    blend = _load_json(logs / "nested_wf_rank" / "blend_volscale_trend.json")

    meta = None
    model_path = None
    for name in ("alpha_rank_v3_vol.meta.json", "alpha_rank_v3.meta.json", "alpha_v2.meta.json"):
        mp = ckpt / "alpha" / name
        meta = _load_json(mp)
        if meta:
            model_path = str(mp).replace(".meta.json", ".joblib")
            break

    report = wf or {}
    source_folds = report.get("folds")
    folds = [f for f in source_folds if isinstance(f, dict)] if isinstance(source_folds, list) else []
    chart_folds = [
        f for f in folds
        if not f.get("error")
        and all(_finite(f.get(key)) is not None for key in ("ret", "sharpe", "test_rank_ic"))
        and _timestamp(f.get("test_end")) is not None
    ]

    mean_sharpe = _finite(report.get("mean_sharpe"))
    frac_positive = _finite(report.get("frac_positive"))
    mean_ic = _finite(report.get("mean_test_rank_ic"))
    n_folds = _count(report.get("n_folds"))
    blend_sharpe = None
    if isinstance(blend, dict):
        blend_block = blend.get("blend")
        if isinstance(blend_block, dict):
            blend_sharpe = _finite(blend_block.get("mean_sharpe"))

    eligible = wf_path == str(wf_candidates[0]) and _has_oos_evidence(report, folds)
    pooled_sharpe = _finite(report.get("pooled_oos_sharpe")) if eligible else None
    oos_days = _count(report.get("n_oos_days")) if eligible else None
    oos_trades = _count(report.get("n_oos_trades")) if eligible else None
    valid_folds = _count(report.get("n_valid_folds")) if eligible else None
    target_status = "unverified"
    if (
        pooled_sharpe is not None
        and (oos_days or 0) >= MIN_OOS_DAYS
        and (oos_trades or 0) >= MIN_OOS_TRADES
        and (valid_folds or 0) >= MIN_OOS_FOLDS
    ):
        target_status = "reached" if pooled_sharpe >= TARGET_SHARPE_MIN else "below"

    ready = readiness_score(
        mean_sharpe=pooled_sharpe if target_status != "unverified" else None,
        frac_positive=frac_positive if target_status != "unverified" else None,
        mean_ic=mean_ic if target_status != "unverified" else None,
        n_folds=valid_folds if target_status != "unverified" else None,
    )

    return {
        "architecture": "rank_alpha_z_sigma",
        "wf_path": wf_path,
        "model_path": model_path,
        "readiness": ready,
        "summary": {
            "mean_sharpe": mean_sharpe,
            "oos_sharpe": pooled_sharpe,
            "trailing_year": _trailing_year(report, folds, oos_days) if eligible else None,
            "oos_days": oos_days,
            "oos_trades": oos_trades,
            "oos_folds": valid_folds,
            "target_sharpe_min": TARGET_SHARPE_MIN,
            "target_sharpe_max": TARGET_SHARPE_MAX,
            "target_status": target_status,
            "target_min_days": MIN_OOS_DAYS,
            "target_min_trades": MIN_OOS_TRADES,
            "target_min_folds": MIN_OOS_FOLDS,
            "median_ret": wf.get("median_ret") if wf else None,
            "mean_ret": wf.get("mean_ret") if wf else None,
            "frac_positive": frac_positive,
            "mean_test_rank_ic": mean_ic,
            "n_folds": n_folds,
            "criterion_sharpe_ge_1": (
                target_status != "unverified" and pooled_sharpe is not None and pooled_sharpe >= 1.0
            ),
            "cv_rank_ic_mean": (meta or {}).get("cv_rank_ic_mean"),
            "holdout_rank_ic": (meta or {}).get("holdout_rank_ic"),
            "blend_sharpe": blend_sharpe,
            "blend_criterion": (blend or {}).get("criterion_sharpe_ge_1")
            if isinstance(blend, dict)
            else None,
            "blend_scope": "legacy_research" if blend is not None else None,
            "score_basis": "alpha_oos" if pooled_sharpe is not None else "legacy_research" if wf else "unavailable",
        },
        "charts": {
            "fold_tags": [str(f.get("test_start") or "")[:7] for f in chart_folds],
            "fold_times": [int(_timestamp(f["test_end"]).timestamp()) - 1 for f in chart_folds],
            "fold_sharpes": [float(f["sharpe"]) for f in chart_folds],
            "fold_rets": [float(f["ret"]) for f in chart_folds],
            "fold_ics": [float(f["test_rank_ic"]) for f in chart_folds],
            "cv_rank_ics": list((meta or {}).get("cv_rank_ics") or []),
        },
        "params": (wf or {}).get("params") or {},
        "protocol": (wf or {}).get("protocol"),
        "board": [
            {
                "id": f"fold-{f.get('fold')}",
                "fold": f.get("fold"),
                "period": f"{str(f.get('test_start') or '')[:10]} → {str(f.get('test_end') or '')[:10]}",
                "ret": f.get("ret"),
                "sharpe": f.get("sharpe"),
                "max_dd": f.get("max_dd"),
                "test_rank_ic": f.get("test_rank_ic"),
                "n_trades": f.get("n_trades"),
            }
            for f in folds
            if f.get("ret") is not None
        ],
    }
