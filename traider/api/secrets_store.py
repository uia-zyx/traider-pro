from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from traider.api.deps import api_jobs_dir

_lock = threading.Lock()

# Ключи, которые можно хранить/показывать в админке (значения маскируются)
SECRET_KEYS = (
    "BCS_REFRESH_TOKEN",
    "BCS_CLIENT_ID",
    "ADMIN_TOKEN",
)

PATH_KEYS = (
    "DATA_DIR",
    "CHECKPOINT_DIR",
    "LOG_DIR",
    "API_JOBS_DIR",
    "APP_ROOT",
)


def secrets_path() -> Path:
    override = os.environ.get("TRAIDER_SECRETS_FILE")
    if override:
        p = Path(override)
    else:
        p = api_jobs_dir().parent / "secrets.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def load_secrets() -> dict[str, str]:
    path = secrets_path()
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if v is not None and str(v).strip()}


def save_secrets(updates: dict[str, str | None], *, merge: bool = True) -> dict[str, str]:
    with _lock:
        cur = load_secrets() if merge else {}
        for k, v in updates.items():
            key = str(k).strip()
            if not key:
                continue
            if v is None or str(v).strip() == "":
                cur.pop(key, None)
            else:
                cur[key] = str(v).strip()
        path = secrets_path()
        path.write_text(json.dumps(cur, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except Exception:
            pass
        return cur


def get_secret(name: str, default: str = "") -> str:
    """Приоритет: process env → secrets.json → default."""
    env = os.environ.get(name)
    if env is not None and str(env).strip():
        return str(env).strip()
    return load_secrets().get(name, default)


def mask_secret(value: str | None, *, keep: int = 4) -> str | None:
    if value is None:
        return None
    s = str(value)
    if not s:
        return ""
    if len(s) <= keep * 2:
        return "*" * len(s)
    return f"{s[:keep]}…{s[-keep:]} ({len(s)} симв.)"


def secrets_overview() -> list[dict[str, Any]]:
    file_secrets = load_secrets()
    rows: list[dict[str, Any]] = []
    for key in SECRET_KEYS:
        env_val = os.environ.get(key)
        file_val = file_secrets.get(key)
        effective = get_secret(key)
        source = (
            "env"
            if env_val and str(env_val).strip()
            else ("file" if file_val else "missing")
        )
        rows.append(
            {
                "key": key,
                "set": bool(effective),
                "source": source,
                "masked": mask_secret(effective) if effective else None,
                "editable": key != "ADMIN_TOKEN" or True,
                "hint": _hint(key),
            }
        )
    # доп. ключи из файла, не из списка
    for key, val in sorted(file_secrets.items()):
        if key in SECRET_KEYS:
            continue
        rows.append(
            {
                "key": key,
                "set": True,
                "source": "file",
                "masked": mask_secret(val),
                "editable": True,
                "hint": "Пользовательский ключ",
            }
        )
    return rows


def paths_overview() -> list[dict[str, Any]]:
    from traider.api.deps import checkpoint_dir, data_dir, log_dir

    mapping = {
        "DATA_DIR": data_dir(),
        "CHECKPOINT_DIR": checkpoint_dir(),
        "LOG_DIR": log_dir(),
        "API_JOBS_DIR": api_jobs_dir(),
        "APP_ROOT": Path(os.environ.get("APP_ROOT") or Path.cwd()),
        "SECRETS_FILE": secrets_path(),
    }
    out = []
    for key, path in mapping.items():
        p = Path(path)
        out.append(
            {
                "key": key,
                "path": str(p),
                "exists": p.exists(),
                "env": os.environ.get(key),
            }
        )
    return out


def _hint(key: str) -> str:
    return {
        "BCS_REFRESH_TOKEN": "Refresh-токен БКС (Мир инвестиций → Токены API)",
        "BCS_CLIENT_ID": "trade-api-write или trade-api-read",
        "ADMIN_TOKEN": "Опциональный пароль админ-панели (заголовок X-Admin-Token)",
    }.get(key, "")
