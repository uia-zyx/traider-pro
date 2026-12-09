from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from sse_starlette.sse import EventSourceResponse

from traider.api.deps import get_job_manager
from traider.api.equity import equity_series
from traider.api.job_results import read_job_json
from traider.api.schemas import CreateJobRequest, JobOut
from traider.sdk.application import ARCHIVED_ALGORITHM_IDS, LEGACY_JOB_IDS, sdk_job_allowed
from traider.sdk.builtins import NOTE_TORCH_ID

router = APIRouter(prefix="/jobs", tags=["jobs"])
_RETIRED_JOBS = LEGACY_JOB_IDS | {"train_alpha", "train_rl"}
_RETIRED_ALGORITHMS = ARCHIVED_ALGORITHM_IDS | {"train_alpha", "train_rl"}


def _job_dir(job_id: str) -> Path:
    return get_job_manager().jobs_dir / job_id


def _out(job) -> JobOut:
    return JobOut(**job.to_dict())


@router.post("", response_model=JobOut, status_code=201)
def create_job(body: CreateJobRequest) -> JobOut:
    algorithm = body.config.get("algorithm_id") if body.type == "train_sdk" else None
    if body.type in _RETIRED_JOBS or (isinstance(algorithm, str) and algorithm in _RETIRED_ALGORITHMS):
        raise HTTPException(status_code=410, detail="Обучение этого алгоритма выведено из Лаборатории")
    if body.type == "train_sdk":
        if not isinstance(algorithm, str) or not isinstance(body.config.get("parameters", {}), dict):
            raise HTTPException(status_code=422, detail="Укажите ID установленного алгоритма и объект параметров")
        if not sdk_job_allowed(algorithm):
            raise HTTPException(status_code=404, detail="Алгоритм SDK не подключён")
        if algorithm == NOTE_TORCH_ID:
            parameters = body.config.get("parameters", {})
            if set(parameters) - {"tickers", "holdout_months"}:
                raise HTTPException(status_code=422, detail="Параметры NoteTorch: акции и месяцы теста")
            months = parameters.get("holdout_months", 12)
            tickers = parameters.get("tickers")
            if type(months) is not int or not 1 <= months <= 24:
                raise HTTPException(status_code=422, detail="Укажите от 1 до 24 месяцев теста")
            if not isinstance(tickers, list) or not all(
                isinstance(ticker, str) and re.fullmatch(r"[A-Z0-9][A-Z0-9_.-]{0,31}", ticker.strip().upper())
                for ticker in tickers
            ) or not 2 <= len({ticker.strip().upper() for ticker in tickers}) <= 30:
                raise HTTPException(status_code=422, detail="Выберите от 2 до 30 уникальных акций")
            body.config["parameters"] = {**parameters, "holdout_months": months}
        if "name" in body.config:
            name = body.config["name"]
            if not isinstance(name, str) or not name.strip() or len(name.strip()) > 80 or not name.isprintable():
                raise HTTPException(status_code=422, detail="Укажите имя до 80 символов в одну строку")
            body.config["name"] = name.strip()
    mgr = get_job_manager()
    try:
        job = mgr.create(body.type, body.config)
    except RuntimeError as e:
        if str(e) == "busy":
            raise HTTPException(status_code=409, detail="a job is already running") from e
        raise HTTPException(status_code=400, detail=str(e)) from e
    return _out(job)


@router.get("", response_model=list[JobOut])
def list_jobs(limit: int = Query(default=50, ge=1, le=500)) -> list[JobOut]:
    return [_out(j) for j in get_job_manager().list_jobs(limit=limit)]


@router.get("/{job_id}", response_model=JobOut)
def get_job(job_id: str) -> JobOut:
    job = get_job_manager().get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return _out(job)


@router.post("/{job_id}/stop", response_model=JobOut)
def stop_job(job_id: str) -> JobOut:
    mgr = get_job_manager()
    if mgr.get(job_id) is None:
        raise HTTPException(status_code=404, detail="job not found")
    return _out(mgr.stop(job_id))


@router.get("/{job_id}/result")
def job_result(job_id: str) -> dict:
    mgr = get_job_manager()
    if mgr.get(job_id) is None:
        raise HTTPException(status_code=404, detail="job not found")
    path = _job_dir(job_id) / "result.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="result not ready")
    try:
        return read_job_json(path)
    except ValueError as e:
        raise HTTPException(status_code=500, detail=f"bad result.json: {e}") from e


@router.get("/{job_id}/holdout-equity")
def job_holdout_equity(job_id: str, limit: int = Query(default=3000, ge=100, le=50_000)) -> dict:
    job = get_job_manager().get(job_id)
    if job is None or job.status != "completed" or not (
        job.type == NOTE_TORCH_ID
        or (job.type == "train_sdk" and job.config.get("algorithm_id") == NOTE_TORCH_ID)
    ):
        raise HTTPException(status_code=404, detail="holdout equity not found")
    root = _job_dir(job_id).resolve()
    path = (root / "note_torch" / "holdout_equity.parquet").resolve()
    if not path.is_relative_to(root):
        raise HTTPException(status_code=404, detail="holdout equity not found")
    return equity_series(path, limit)


@router.get("/{job_id}/events")
async def job_events(job_id: str):
    mgr = get_job_manager()
    if mgr.get(job_id) is None:
        raise HTTPException(status_code=404, detail="job not found")
    log_path = _job_dir(job_id) / "job.log"

    async def gen():
        pos = 0
        while True:
            job = mgr.get(job_id)
            if job is None:
                break
            if log_path.is_file():
                with log_path.open(encoding="utf-8", errors="replace") as log:
                    log.seek(pos)
                    while line := log.readline():
                        if not line.endswith("\n") and job.status in ("queued", "running"):
                            break
                        pos = log.tell()
                        yield {
                            "event": "log",
                            "data": json.dumps({"line": line.rstrip("\r\n")}, ensure_ascii=False),
                        }
            yield {
                "event": "status",
                "data": json.dumps(job.to_dict(), ensure_ascii=False),
            }
            if job.status in ("completed", "failed", "stopped"):
                yield {
                    "event": "done",
                    "data": json.dumps(job.to_dict(), ensure_ascii=False),
                }
                break
            await asyncio.sleep(0.8)

    return EventSourceResponse(gen())
