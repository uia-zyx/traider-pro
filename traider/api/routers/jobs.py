from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from sse_starlette.sse import EventSourceResponse

from traider.api.deps import get_job_manager
from traider.api.schemas import CreateJobRequest, JobOut

router = APIRouter(prefix="/jobs", tags=["jobs"])


def _job_dir(job_id: str) -> Path:
    return get_job_manager().jobs_dir / job_id


def _out(job) -> JobOut:
    return JobOut(**job.to_dict())


@router.post("", response_model=JobOut, status_code=201)
def create_job(body: CreateJobRequest) -> JobOut:
    mgr = get_job_manager()
    try:
        job = mgr.create(body.type, body.config)
    except RuntimeError as e:
        if str(e) == "busy":
            raise HTTPException(status_code=409, detail="a job is already running") from e
        raise HTTPException(status_code=400, detail=str(e)) from e
    return _out(job)


@router.get("", response_model=list[JobOut])
def list_jobs(limit: int = 50) -> list[JobOut]:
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
        # also check e2e metrics path from config
        job = mgr.get(job_id)
        cfg = (job.config if job else {}) or {}
        alt = Path(str(cfg.get("out_dir") or "logs/backtest_alpha_holdout")) / "e2e_metrics.json"
        if alt.exists():
            return json.loads(alt.read_text(encoding="utf-8"))
        raise HTTPException(status_code=404, detail="result not ready")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=500, detail=f"bad result.json: {e}") from e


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
            if log_path.exists():
                data = log_path.read_text(encoding="utf-8", errors="replace")
                if len(data) > pos:
                    chunk = data[pos:]
                    pos = len(data)
                    for line in chunk.splitlines():
                        yield {
                            "event": "log",
                            "data": json.dumps({"line": line}, ensure_ascii=False),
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
