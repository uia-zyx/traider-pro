"""Read and persist the result produced by an individual job."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any


def json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_job_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return json_safe(data)


def collect_job_result(job_type: str, job_dir: Path) -> dict | None:
    sdk_report = job_dir / "sdk-result.json"
    if sdk_report.is_file():
        envelope = read_job_json(sdk_report)
        payload = envelope.get("payload")
        algorithm_id = envelope.get("algorithm_id")
        if not isinstance(payload, dict) or not isinstance(algorithm_id, str) or not isinstance(envelope.get("ok"), bool):
            raise ValueError("Invalid training SDK result envelope")
        result = {**payload, "ok": envelope["ok"], "training_algorithm": algorithm_id}
        write_json(job_dir / "result.json", result)
        return result

    artifact = {
        "nested_wf_rank": job_dir / "latest.json",
        "policy_benchmark": job_dir / "benchmark.json",
        "train_note_torch": job_dir / "note_torch" / "result.json",
    }.get(job_type)
    result = read_job_json(artifact) if artifact is not None and artifact.is_file() else None
    if result is None:
        log = (job_dir / "job.log").read_text(encoding="utf-8", errors="replace")
        decoder = json.JSONDecoder()
        for match in reversed(list(re.finditer(r"^\{", log, re.MULTILINE))):
            try:
                entry, _ = decoder.raw_decode(log, match.start())
            except ValueError:
                continue
            if isinstance(entry, dict) and "ok" in entry and "logger" not in entry:
                result = json_safe(entry)
                break
    if result is not None:
        write_json(job_dir / "result.json", result)
    return result
