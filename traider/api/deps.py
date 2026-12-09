from __future__ import annotations

import os
from pathlib import Path

from traider.api.jobs import JobManager

_job_manager: JobManager | None = None


def data_dir() -> Path:
    return Path(os.environ.get("DATA_DIR", "data"))


def checkpoint_dir() -> Path:
    return Path(os.environ.get("CHECKPOINT_DIR", "checkpoints"))


def log_dir() -> Path:
    return Path(os.environ.get("LOG_DIR", "logs/traider"))


def api_jobs_dir() -> Path:
    root = Path(os.environ.get("API_JOBS_DIR", "")) or (log_dir().parent / "api" / "jobs")
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_job_manager() -> JobManager:
    global _job_manager
    if _job_manager is None:
        _job_manager = JobManager(api_jobs_dir())
    return _job_manager
