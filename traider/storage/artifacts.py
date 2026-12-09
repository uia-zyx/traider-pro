"""S3-compatible artifact store for models / results (MinIO, AWS S3, R2, …).

Env:
  ARTIFACT_S3_ENDPOINT   e.g. http://minio:9000  (empty → disabled)
  ARTIFACT_S3_BUCKET     default traider
  ARTIFACT_S3_ACCESS_KEY
  ARTIFACT_S3_SECRET_KEY
  ARTIFACT_S3_REGION     default us-east-1
  ARTIFACT_S3_SECURE     1/0 (default 0 for local MinIO)
  ARTIFACT_PREFIX        default traider
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from traider.logutil import get_logger

log = get_logger("traider.storage.artifacts")


def enabled() -> bool:
    return bool(str(os.environ.get("ARTIFACT_S3_ENDPOINT") or "").strip())


def _client():
    try:
        import boto3
        from botocore.client import Config
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("boto3 required for artifact store: pip install boto3") from e

    endpoint = str(os.environ.get("ARTIFACT_S3_ENDPOINT") or "").strip()
    region = str(os.environ.get("ARTIFACT_S3_REGION") or "us-east-1")
    secure = str(os.environ.get("ARTIFACT_S3_SECURE") or "0").strip() in {"1", "true", "yes"}
    return boto3.client(
        "s3",
        endpoint_url=endpoint if endpoint else None,
        aws_access_key_id=os.environ.get("ARTIFACT_S3_ACCESS_KEY") or "minioadmin",
        aws_secret_access_key=os.environ.get("ARTIFACT_S3_SECRET_KEY") or "minioadmin",
        region_name=region,
        use_ssl=secure,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )


def _bucket() -> str:
    return str(os.environ.get("ARTIFACT_S3_BUCKET") or "traider")


def _prefix() -> str:
    return str(os.environ.get("ARTIFACT_PREFIX") or "traider").strip().strip("/")


def ensure_bucket() -> None:
    if not enabled():
        return
    client = _client()
    bucket = _bucket()
    try:
        client.head_bucket(Bucket=bucket)
    except Exception:
        try:
            client.create_bucket(Bucket=bucket)
            log.info("created bucket %s", bucket)
        except Exception as e:
            log.warning("create_bucket %s: %s", bucket, e)


def upload_file(local: Path | str, key: str) -> str | None:
    """Upload file → s3://bucket/prefix/key. Returns URI or None if disabled."""
    if not enabled():
        return None
    path = Path(local)
    if not path.is_file():
        raise FileNotFoundError(path)
    ensure_bucket()
    client = _client()
    full_key = f"{_prefix()}/{key.lstrip('/')}"
    client.upload_file(str(path), _bucket(), full_key)
    uri = f"s3://{_bucket()}/{full_key}"
    log.info("uploaded %s → %s", path.name, uri)
    return uri


def upload_json(obj: Any, key: str) -> str | None:
    if not enabled():
        return None
    ensure_bucket()
    client = _client()
    full_key = f"{_prefix()}/{key.lstrip('/')}"
    body = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
    client.put_object(Bucket=_bucket(), Key=full_key, Body=body, ContentType="application/json")
    uri = f"s3://{_bucket()}/{full_key}"
    log.info("uploaded json → %s", uri)
    return uri


def download_file(key: str, local: Path | str) -> Path | None:
    if not enabled():
        return None
    path = Path(local)
    path.parent.mkdir(parents=True, exist_ok=True)
    client = _client()
    full_key = f"{_prefix()}/{key.lstrip('/')}"
    client.download_file(_bucket(), full_key, str(path))
    return path


def publish_note_torch(art_dir: Path | str, *, run_id: str | None = None) -> dict[str, Any]:
    """Push note_torch checkpoints + result to object storage."""
    root = Path(art_dir)
    stamp = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"models/note_torch/{stamp}"
    out: dict[str, Any] = {"ok": False, "enabled": enabled(), "run_id": stamp, "uris": {}}
    if not enabled():
        out["note"] = "ARTIFACT_S3_ENDPOINT not set — local only"
        return out
    uris: dict[str, str] = {}
    for name in ("best.pt", "note_rppo.pt", "note_stage1.pt", "result.json", "REPORT.md"):
        p = root / name
        if p.is_file():
            uri = upload_file(p, f"{base}/{name}")
            if uri:
                uris[name] = uri
    # Also publish as "latest" pointers
    for name in ("best.pt", "result.json", "REPORT.md"):
        p = root / name
        if p.is_file():
            uri = upload_file(p, f"models/note_torch/latest/{name}")
            if uri:
                uris[f"latest/{name}"] = uri
    out["ok"] = bool(uris)
    out["uris"] = uris
    return out
