"""Paths and atomic JSON writes for settings changed at runtime."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

LIQUID_UNIVERSE = "universe_liquid.json"
SPECULATE_UNIVERSE = "universe_speculate.json"
PLATFORM_PREFS = "platform_prefs.json"


def _app_root() -> Path:
    return Path(os.environ.get("APP_ROOT") or ".")


def data_root(data_dir: Path | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    configured = os.environ.get("DATA_DIR")
    return Path(configured) if configured else _app_root() / "data"


def state_path(name: str, *, data_dir: Path | None = None) -> Path:
    return data_root(data_dir) / "state" / name


def resolve_state_path(name: str, *, data_dir: Path | None = None) -> Path:
    """Prefer saved state, then a legacy preferences file, then the shipped config."""
    state = state_path(name, data_dir=data_dir)
    if state.is_file():
        return state
    legacy = data_root(data_dir) / name
    if name == PLATFORM_PREFS and legacy.is_file():
        return legacy
    return _app_root() / "configs" / name


def read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    staged = Path(handle.name)
    try:
        with handle:
            handle.write(content)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
