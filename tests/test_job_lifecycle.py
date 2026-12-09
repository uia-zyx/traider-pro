import os
import sys
import threading
import time

import pytest

from traider.api import jobs
from traider.api.job_results import read_job_json


def _wait_for(manager, job_id, status):
    for _ in range(500):
        job = manager.get(job_id)
        if job.status in status:
            return job
        time.sleep(0.01)
    pytest.fail(f"job remained {job.status}")


def test_one_queue_slot_and_stop_before_spawn(tmp_path, monkeypatch):
    held = threading.Event()
    release = threading.Event()

    def prepare(*_args):
        held.set()
        release.wait(5)
        return [sys.executable, "-c", "raise RuntimeError('must not run')"]

    monkeypatch.setattr(jobs, "build_job_command", prepare)
    manager = jobs.JobManager(tmp_path)
    job = manager.create("build_features", {})
    try:
        assert held.wait(5)
        with pytest.raises(RuntimeError, match="busy"):
            manager.create("build_features", {})
        assert manager.stop(job.id).status == "stopped"
    finally:
        release.set()
    for _ in range(500):
        if manager.active_job() is None:
            break
        time.sleep(0.01)
    assert manager.active_job() is None
    persisted = read_job_json(tmp_path / job.id / "job.json")
    assert persisted["status"] == "stopped"
    assert persisted["pid"] is None


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")
def test_stopping_active_job_preserves_stopped_state(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "build_job_command", lambda *_: [
        sys.executable, "-c", "import time; time.sleep(60)",
    ])
    manager = jobs.JobManager(tmp_path)
    job = manager.create("build_features", {})
    _wait_for(manager, job.id, {"running"})
    assert manager.stop(job.id).status == "stopped"
    for _ in range(500):
        if manager.active_job() is None:
            break
        time.sleep(0.01)
    assert manager.active_job() is None
    stored = read_job_json(tmp_path / job.id / "job.json")
    assert stored["status"] == "stopped"
    assert stored["exit_code"] < 0


def test_job_reads_result_before_status_and_ignores_trailing_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "build_job_command", lambda *_: [
        sys.executable, "-c",
        'print(\'{\\n"ok": false, "error": "empty", "sharpe": NaN\\n}\'); print(\'{"logger":"diagnostics"}\')',
    ])
    manager = jobs.JobManager(tmp_path)
    job = manager.create("train_rl_sweep", {})
    finished = _wait_for(manager, job.id, {"completed", "failed"})
    result = read_job_json(tmp_path / job.id / "result.json")
    assert finished.status == "failed"
    assert finished.error == "empty"
    assert result == {"ok": False, "error": "empty", "sharpe": None}
    assert manager.stop(job.id).status == "failed"
