from __future__ import annotations

import os
import threading
from pathlib import Path

from traider.api.jobs import JobManager

_job_manager: JobManager | None = None
_job_manager_lock = threading.Lock()


def data_dir() -> Path:
    return Path(os.environ.get("DATA_DIR", "data"))


def checkpoint_dir() -> Path:
    return Path(os.environ.get("CHECKPOINT_DIR", "checkpoints"))


def log_dir() -> Path:
    return Path(os.environ.get("LOG_DIR", "logs/traider"))


def api_jobs_dir() -> Path:
    configured = os.environ.get("API_JOBS_DIR")
    root = Path(configured) if configured else log_dir().parent / "api" / "jobs"
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_job_manager() -> JobManager:
    global _job_manager
    with _job_manager_lock:
        if _job_manager is None:
            _job_manager = JobManager(api_jobs_dir())
        return _job_manager
