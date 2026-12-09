"""Platform preferences persisted on the server (shared across clients)."""
from __future__ import annotations

import math
import threading
import time
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from traider.data.runtime_state import (
    PLATFORM_PREFS,
    read_json_object,
    resolve_state_path,
    state_path,
    write_json_atomic,
)

router = APIRouter(prefix="/prefs", tags=["prefs"])
_prefs_lock = threading.Lock()

DEFAULT_PREFS: dict[str, Any] = {
    "watch_tickers": ["SBER", "GAZP", "LKOH", "YDEX"],
    "trade_tickers": [
        "SBER",
        "GAZP",
        "LKOH",
        "GMKN",
        "ROSN",
        "NVTK",
        "MTSS",
        "MAGN",
        "ALRS",
        "MOEX",
    ],
    "default_leverage": 1.0,
    "virtual_cash": 1_000_000.0,
    "default_signal": "alpha",
    "sim_lookback_days": 180,
    "order_qty_lots": 1,
    "notes": "",
}


def _normalize(raw: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(DEFAULT_PREFS)
    if not isinstance(raw, dict):
        return out

    def _tickers(v: Any) -> list[str]:
        if not isinstance(v, list):
            return []
        seen: set[str] = set()
        rows: list[str] = []
        for x in v:
            t = str(x or "").strip().upper()
            if not t or t in seen:
                continue
            seen.add(t)
            rows.append(t)
        return rows

    for key in ("watch_tickers", "trade_tickers"):
        if isinstance(raw.get(key), list):
            out[key] = _tickers(raw[key])
    try:
        lev = float(raw.get("default_leverage", out["default_leverage"]))
        out["default_leverage"] = max(1.0, min(20.0, lev))
    except (TypeError, ValueError):
        pass
    try:
        cash = float(raw.get("virtual_cash", out["virtual_cash"]))
        if math.isfinite(cash) and cash > 0:
            out["virtual_cash"] = cash
    except (TypeError, ValueError):
        pass
    out["default_signal"] = "alpha"
    try:
        days = int(raw.get("sim_lookback_days", out["sim_lookback_days"]))
        out["sim_lookback_days"] = max(30, min(800, days))
    except (TypeError, ValueError):
        pass
    try:
        lots = int(raw.get("order_qty_lots", out["order_qty_lots"]))
        out["order_qty_lots"] = max(1, min(1000, lots))
    except (TypeError, ValueError):
        pass
    notes = raw.get("notes")
    if isinstance(notes, str):
        out["notes"] = notes[:2000]
    if raw.get("updated_at"):
        out["updated_at"] = raw["updated_at"]
    return out


def load_prefs() -> dict[str, Any]:
    return _normalize(read_json_object(resolve_state_path(PLATFORM_PREFS)))


def update_prefs(patch: dict[str, Any]) -> dict[str, Any]:
    with _prefs_lock:
        cleaned = _normalize({**load_prefs(), **patch})
        cleaned["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_json_atomic(state_path(PLATFORM_PREFS), cleaned)
        return cleaned


class PrefsBody(BaseModel):
    watch_tickers: list[str] | None = None
    trade_tickers: list[str] | None = None
    default_leverage: float | None = Field(default=None, ge=1, le=20)
    virtual_cash: float | None = Field(default=None, gt=0)
    default_signal: str | None = None
    sim_lookback_days: int | None = Field(default=None, ge=30, le=800)
    order_qty_lots: int | None = Field(default=None, ge=1, le=1000)
    notes: str | None = None


@router.get("/platform")
def get_platform_prefs() -> dict[str, Any]:
    prefs = load_prefs()
    prefs["path"] = str(resolve_state_path(PLATFORM_PREFS))
    return prefs


@router.put("/platform")
def put_platform_prefs(body: PrefsBody) -> dict[str, Any]:
    patch = body.model_dump(exclude_none=True)
    if not patch:
        raise HTTPException(status_code=400, detail="пустой запрос")
    return update_prefs(patch)
