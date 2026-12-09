"""Speculate pipeline: screen MOEX → apply tickers → hand off to train/trade."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from traider.api.routers.prefs import load_prefs, save_prefs

router = APIRouter(prefix="/pipeline", tags=["pipeline"])

SPEC_PATH = Path("configs/universe_speculate.json")
LIQUID_PATH = Path("configs/universe_liquid.json")


class ScreenBody(BaseModel):
    top_n: int = Field(default=15, ge=3, le=60)
    min_median_volume: float = Field(default=0.0, ge=0)
    min_bars: int = Field(default=80, ge=40)
    interval: str = Field(default="1h", pattern="^(1h|1d)$")
    min_valtoday: float = Field(default=5_000_000.0, ge=0)
    force_board: bool = False
    apply: bool = False


class ApplyBody(BaseModel):
    tickers: list[str] = Field(..., min_length=2)
    also_watch: bool = False
    default_signal: str | None = Field(
        default=None,
        description="alpha | note_torch — алгоритм для торговли после пайплайна",
    )


def _normalize_signal(raw: str | None) -> str:
    s = (raw or "alpha").strip().lower()
    if s in {"note", "note_torch", "rl_note"}:
        return "note_torch"
    return "alpha"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@router.get("/status")
def pipeline_status() -> dict[str, Any]:
    spec = _read_json(SPEC_PATH) or {}
    prefs = load_prefs()
    return {
        "ok": True,
        "speculate": {
            "path": str(SPEC_PATH) if SPEC_PATH.exists() else None,
            "n": spec.get("n") or len(spec.get("tickers") or []),
            "tickers": spec.get("tickers") or [],
            "screen": (spec.get("screen") or [])[:40],
            "params": spec.get("params"),
        },
        "trade_tickers": prefs.get("trade_tickers") or [],
        "default_signal": prefs.get("default_signal") or "alpha",
    }


@router.post("/screen")
def pipeline_screen(body: ScreenBody) -> dict[str, Any]:
    from traider.data.speculate_screen import build_and_save_speculate

    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    try:
        payload = build_and_save_speculate(
            data_dir,
            SPEC_PATH,
            top_n=int(body.top_n),
            min_median_volume=float(body.min_median_volume),
            min_bars=int(body.min_bars),
            interval="1d" if body.interval == "1d" else "1h",
            min_valtoday=float(body.min_valtoday),
            force_board=bool(body.force_board),
            fetch_remote=True,
            also_liquid=True,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)[:400]) from e

    if body.apply and payload.get("tickers"):
        prefs = load_prefs()
        prefs["trade_tickers"] = [str(t).upper() for t in payload["tickers"]]
        prefs["default_signal"] = _normalize_signal(prefs.get("default_signal"))
        save_prefs(prefs)

    return {"ok": True, **payload}


@router.post("/apply")
def pipeline_apply(body: ApplyBody) -> dict[str, Any]:
    tickers = [str(t).upper().strip() for t in body.tickers if str(t).strip()]
    # unique preserve order
    seen: set[str] = set()
    uniq: list[str] = []
    for t in tickers:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    if len(uniq) < 2:
        raise HTTPException(status_code=400, detail="нужно ≥2 тикера")

    prefs = load_prefs()
    prefs["trade_tickers"] = uniq
    prefs["default_signal"] = _normalize_signal(body.default_signal or prefs.get("default_signal"))
    if body.also_watch:
        prefs["watch_tickers"] = uniq[:12]
    save_prefs(prefs)

    # Keep liquid universe aligned for train jobs
    screen = []
    prev = _read_json(SPEC_PATH) or {}
    by = {str(r.get("ticker")).upper(): r for r in (prev.get("screen") or []) if r.get("ticker")}
    for t in uniq:
        screen.append(by.get(t) or {"ticker": t, "score": None, "style": "speculative"})
    payload = {
        "tickers": uniq,
        "n": len(uniq),
        "styles": {t: "speculative" for t in uniq},
        "screen": screen,
        "kind": "speculate",
        "source": "pipeline_apply",
    }
    SPEC_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPEC_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    LIQUID_PATH.write_text(
        json.dumps({**payload, "source": "pipeline_apply"}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "ok": True,
        "trade_tickers": uniq,
        "n": len(uniq),
        "default_signal": prefs["default_signal"],
    }
