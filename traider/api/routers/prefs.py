"""Platform preferences persisted on the server (shared across clients)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/prefs", tags=["prefs"])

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


def _prefs_path() -> Path:
    root = Path(os.environ.get("APP_ROOT") or Path.cwd())
    cfg = root / "configs" / "platform_prefs.json"
    if cfg.parent.exists() or not (root / "data").exists():
        return cfg
    return root / "data" / "platform_prefs.json"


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

    watch = _tickers(raw.get("watch_tickers"))
    trade = _tickers(raw.get("trade_tickers"))
    if watch:
        out["watch_tickers"] = watch
    if trade:
        out["trade_tickers"] = trade
    try:
        lev = float(raw.get("default_leverage", out["default_leverage"]))
        out["default_leverage"] = max(1.0, min(20.0, lev))
    except (TypeError, ValueError):
        pass
    try:
        cash = float(raw.get("virtual_cash", out["virtual_cash"]))
        if cash > 0:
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
    path = _prefs_path()
    if not path.exists():
        return _normalize(None)
    try:
        return _normalize(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return _normalize(None)


def save_prefs(data: dict[str, Any]) -> dict[str, Any]:
    path = _prefs_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = _normalize(data)
    cleaned["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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
    prefs["path"] = str(_prefs_path())
    return prefs


@router.put("/platform")
def put_platform_prefs(body: PrefsBody) -> dict[str, Any]:
    cur = load_prefs()
    patch = body.model_dump(exclude_none=True)
    if not patch:
        raise HTTPException(status_code=400, detail="пустой запрос")
    cur.update(patch)
    return save_prefs(cur)
