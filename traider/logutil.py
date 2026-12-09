"""Structured logging for traider (replaces print-based diagnostics)."""
from __future__ import annotations

import json
import logging
import os
import sys
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_run_id: ContextVar[str] = ContextVar("run_id", default="")
_extra: ContextVar[dict[str, Any]] = ContextVar("log_extra", default={})


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "run_id": _run_id.get() or os.environ.get("TRAIDER_RUN_ID", ""),
        }
        payload.update(_extra.get() or {})
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        for key in ("ticker", "stage", "steps", "metric", "value"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload, ensure_ascii=False, default=str)


def rl_simulations_dir() -> Path:
    """Storage root for RL equity and simulation reports served by the API."""
    return Path(os.environ.get("LOG_DIR", "logs/traider")).parent / "simulations"


def setup_logging(level: str | None = None) -> None:
    root = logging.getLogger()
    if any(isinstance(h, logging.StreamHandler) and getattr(h, "_traider", False) for h in root.handlers):
        return
    lvl = (level or os.environ.get("TRAIDER_LOG_LEVEL") or "INFO").upper()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    handler._traider = True  # type: ignore[attr-defined]
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(lvl)


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)


def set_run_context(run_id: str, **kwargs: Any) -> None:
    _run_id.set(run_id)
    cur = dict(_extra.get() or {})
    cur.update(kwargs)
    _extra.set(cur)
