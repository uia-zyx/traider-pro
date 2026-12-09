"""Catalog identities link a stored model to allowed terminal operations."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from traider.api.deps import checkpoint_dir, get_job_manager
from traider.api.job_results import read_job_json
from traider.api.jobs import Job
from traider.sdk.builtins import CROSS_SECTIONAL_ID, NOTE_TORCH_ID, PORTFOLIO_RL_ID

_JOB_MODELS = {
    PORTFOLIO_RL_ID: ("portfolio_rl", "Портфельная RL-модель", "portfolio-rl.pt"),
    NOTE_TORCH_ID: ("note_torch", "NoteTorch", "note_torch/best.pt"),
    CROSS_SECTIONAL_ID: ("cross_sectional", "Кросс-секционная модель", "cross-sectional.pt"),
}


def _safe_file(root: Path, relative: str, suffix: str) -> Path | None:
    base = root.resolve()
    name = Path(relative)
    if name.is_absolute() or ".." in name.parts or "\\" in relative:
        return None
    try:
        candidate = (base / name).resolve()
        if candidate.is_relative_to(base) and candidate.suffix == suffix and candidate.is_file():
            return candidate
    except (OSError, RuntimeError, ValueError):
        return None
    return None


def _read_report(path: Path | None) -> dict[str, Any]:
    if path is not None:
        try:
            return read_job_json(path)
        except (ValueError, OSError):
            pass
    return {}


def _training_entry(job: Job) -> tuple[dict, Path | None] | None:
    if job.status != "completed":
        return None
    algorithm = job.config.get("algorithm_id") if job.type == "train_sdk" else job.type
    if not isinstance(algorithm, str) or algorithm not in _JOB_MODELS:
        return None
    base = get_job_manager().jobs_dir.resolve()
    root = (base / job.id).resolve()
    if root.parent != base:
        return None
    kind, title, relative = _JOB_MODELS[algorithm]
    report = _read_report(_safe_file(root, "result.json", ".json"))
    if not report:
        return None

    artifact = _safe_file(root, relative, ".pt")
    historic = kind == "cross_sectional"
    rejected = report.get("status") == "rejected" or report.get("acceptable") is False
    status = "archived" if historic else "rejected" if rejected else "research_candidate"
    snapshot = bool(kind == "note_torch" and artifact is not None)
    if snapshot:
        reason = "Доступен диагностический снимок. Текущий режим оценки не подтверждает запуск торговых заявок."
    elif kind == "note_torch":
        reason = "Чекпоинт выбранного прогона недоступен. Сохранённый отчёт можно открыть."
    else:
        reason = "Доступен сохранённый результат симуляции."
    config_name = job.config.get("name")
    return {
        "id": f"job:{job.id}", "name": config_name if isinstance(config_name, str) and config_name else title,
        "algorithm_id": algorithm, "kind": kind, "finished_at": job.finished_at,
        "tickers": report.get("tickers") or [], "status": status, "job_id": job.id,
        "holdout": report.get("holdout"), "reason": reason,
        "capabilities": {"manual": True, "signal": snapshot, "auto": False, "real_auto": False},
    }, artifact


def _alpha_entry(model_id: str) -> tuple[dict, Path] | None:
    path = _safe_file(checkpoint_dir(), model_id, ".joblib")
    if path is None:
        return None
    root = checkpoint_dir()
    meta_name = Path(model_id).with_suffix(".meta.json").as_posix()
    meta = _read_report(_safe_file(root, meta_name, ".json")) or _read_report(
        _safe_file(root, model_id + ".meta.json", ".json")
    )
    denied = meta.get("live_eligible") is False or meta.get("status") == "rejected"
    approved = not denied and meta.get("trading_eligible") is True
    try:
        when = _finished_at(meta.get("trained_at"), path.stat().st_mtime)
    except OSError:
        return None
    reason = "Доступны диагностический расчёт и виртуальный запуск."
    if approved:
        reason = "В метаданных сохранён допуск к торговому исполнению."
    elif denied:
        reason = "Модель отклонена по метаданным проверки."
    return {
        "id": model_id, "name": meta.get("run_name") or path.stem,
        "algorithm_id": "train_alpha_rank", "kind": "alpha", "finished_at": when,
        "tickers": meta.get("tickers") or [], "status": "validated" if approved else "rejected" if denied else "archived",
        "holdout": meta.get("holdout"), "reason": reason,
        "capabilities": {"manual": True, "signal": True, "auto": not denied, "real_auto": approved},
    }, path


def _finished_at(timestamp: object, mtime: float) -> str:
    if isinstance(timestamp, str):
        try:
            finished = datetime.fromisoformat(timestamp)
            if finished.tzinfo is None:
                finished = finished.replace(tzinfo=timezone.utc)
            return finished.astimezone(timezone.utc).isoformat()
        except ValueError:
            pass
    return datetime.fromtimestamp(mtime, timezone.utc).isoformat()


def list_catalog(legacy: list[dict]) -> list[dict]:
    items = [
        item[0] for job in get_job_manager().list_jobs(limit=500)
        if (item := _training_entry(job)) is not None
    ]
    for model in legacy:
        if model.get("kind") == "alpha":
            item = _alpha_entry(model["id"])
            if item is not None:
                items.append(item[0])
        else:
            items.append({
                "id": model["id"], "name": model["name"], "algorithm_id": "train_rl_sweep",
                "kind": "rl", "finished_at": _finished_at(model.get("trained_at"), model["mtime"]),
                "tickers": model.get("tickers") or [], "status": "archived",
                "holdout": model.get("holdout"), "reason": "Архивная политика для одной бумаги.",
                "capabilities": {"manual": True, "signal": False, "auto": False, "real_auto": False},
            })
    return sorted(items, key=lambda item: item["finished_at"] or "", reverse=True)


def resolve_catalog_model(model_id: str, capability: str) -> tuple[dict, Path]:
    if model_id.startswith("job:"):
        job = get_job_manager().get(model_id.removeprefix("job:"))
        item = _training_entry(job) if job is not None else None
    else:
        item = _alpha_entry(model_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Модель не найдена в каталоге")
    entry, path = item
    if not entry["capabilities"].get(capability) or path is None:
        raise HTTPException(status_code=409, detail=entry["reason"] or "Действие недоступно для модели")
    return entry, path


def alpha_model_id(model_path: object) -> str | None:
    if not isinstance(model_path, str) or not model_path:
        return None
    root = checkpoint_dir().resolve()
    try:
        path = Path(model_path).resolve()
        if path.suffix == ".joblib" and path.is_relative_to(root):
            identity = path.relative_to(root).as_posix()
            return identity if _safe_file(root, identity, ".joblib") else None
    except (OSError, RuntimeError, ValueError):
        pass
    return None
