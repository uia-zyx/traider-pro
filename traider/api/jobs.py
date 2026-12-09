"""Job manager for alpha / features / backtest CLI subprocesses."""
from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from traider.api.job_commands import build_job_command
from traider.api.job_results import collect_job_result, write_json
from traider.api.schemas import JobType

JobStatus = Literal["queued", "running", "completed", "failed", "stopped"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Job:
    id: str
    type: JobType
    status: JobStatus
    created_at: str
    config: dict[str, Any] = field(default_factory=dict)
    started_at: str | None = None
    finished_at: str | None = None
    pid: int | None = None
    exit_code: int | None = None
    error: str | None = None
    log_path: str | None = None
    result_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class JobManager:
    """Runs at most one heavy CLI job via subprocess."""

    def __init__(self, jobs_dir: Path):
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._proc: subprocess.Popen[str] | None = None
        self._active_id: str | None = None
        self._load_existing()

    def _load_existing(self) -> None:
        for path in sorted(self.jobs_dir.glob("*/job.json"), reverse=True):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                job = Job(**{k: raw[k] for k in Job.__dataclass_fields__ if k in raw})
                if job.id != path.parent.name:
                    continue
                if job.status in ("queued", "running"):
                    job.status = "failed"
                    job.error = "interrupted (api restart)"
                    job.finished_at = _utc_now()
                    self._persist(job)
                self._jobs[job.id] = job
            except Exception:
                continue

    def list_jobs(self, limit: int = 50) -> list[Job]:
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return items[:limit]

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def active_job(self) -> Job | None:
        with self._lock:
            if not self._active_id:
                return None
            return self._jobs.get(self._active_id)

    def create(self, job_type: JobType, config: dict[str, Any]) -> Job:
        with self._lock:
            if self._active_id is not None:
                raise RuntimeError("busy")

            job_id = uuid.uuid4().hex[:12]
            job_dir = self.jobs_dir / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            log_path = job_dir / "job.log"
            result_path = job_dir / "result.json"
            cfg_path = job_dir / "config.json"
            cfg = dict(config or {})
            cfg_path.write_text(
                json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

            job = Job(
                id=job_id,
                type=job_type,
                status="queued",
                created_at=_utc_now(),
                config=cfg,
                log_path=str(log_path),
                result_path=str(result_path),
            )
            self._jobs[job_id] = job
            self._persist(job)
            self._active_id = job_id

        threading.Thread(
            target=self._run, args=(job_id,), name=f"job-{job_id}", daemon=True
        ).start()
        return job

    def _run(self, job_id: str) -> None:
        job = self.get(job_id)
        if job is None:
            return
        job_dir = self.jobs_dir / job_id
        log_path = job_dir / "job.log"
        code = None
        error = None
        try:
            cmd = build_job_command(job, job_dir)
            with log_path.open("w", encoding="utf-8") as logf:
                logf.write(f"$ {shlex.join(cmd)}\n\n")
                logf.flush()
                with self._lock:
                    if job.status == "stopped":
                        return
                    proc = subprocess.Popen(
                        cmd,
                        stdout=logf,
                        stderr=subprocess.STDOUT,
                        text=True,
                        env={**os.environ, "PYTHONUNBUFFERED": "1"},
                        start_new_session=os.name != "nt",
                    )
                    self._proc = proc
                    job.pid = proc.pid
                    job.status = "running"
                    job.started_at = _utc_now()
                    self._persist(job)
                code = proc.wait()

            with self._lock:
                if job.status == "stopped":
                    return
            result = collect_job_result(job.type, job_dir)
            if code != 0:
                error = str((result or {}).get("error") or f"exit_code={code}")
            elif result is not None and result.get("ok") is False:
                error = str(result.get("error") or "job reported failure")
            elif result is not None and job.type in ("train_alpha_rank", "nested_wf_rank"):
                evaluation = result if job.type == "nested_wf_rank" else result.get("walk_forward")
                root = Path(os.environ.get("LOG_DIR", "logs/traider")).parent
                if isinstance(evaluation, dict):
                    write_json(root / "nested_wf_rank" / "latest.json", evaluation)
        except Exception as exc:
            error = str(exc)
        finally:
            with self._lock:
                if self._active_id == job_id:
                    self._active_id = None
                    self._proc = None
                job.exit_code = code
                if job.status != "stopped":
                    job.status = "failed" if error is not None else "completed"
                    job.error = error
                    job.finished_at = _utc_now()
                self._persist(job)

    def stop(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs[job_id]
            if job.status not in ("queued", "running"):
                return job
            proc = self._proc if self._active_id == job_id else None
            if proc is not None:
                if proc.poll() is not None:
                    return job
                try:
                    if os.name == "nt":
                        proc.terminate()
                    else:
                        os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            job.status = "stopped"
            job.finished_at = _utc_now()
            job.error = "stopped by user"
            self._persist(job)
            return job

    def _persist(self, job: Job) -> None:
        write_json(self.jobs_dir / job.id / "job.json", job.to_dict())
