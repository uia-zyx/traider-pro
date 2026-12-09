"""Append-only orderbook snapshot recorder for later microstructure features."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def recorder_path(root: str | Path, ticker: str) -> Path:
    day = datetime.now(timezone.utc).strftime("%Y%m%d")
    p = Path(root) / "orderbook" / day
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{ticker.upper()}.jsonl"


def append_snapshot(
    root: str | Path,
    ticker: str,
    snapshot: dict[str, Any],
    *,
    ts: str | None = None,
) -> Path:
    """Write one JSONL snapshot. Safe to call from live WS handlers."""
    path = recorder_path(root, ticker)
    payload = {
        "ts": ts or datetime.now(timezone.utc).isoformat(),
        "ticker": ticker.upper(),
        **snapshot,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return path
