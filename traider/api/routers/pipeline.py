"""Speculate pipeline: screen MOEX → apply tickers → hand off to train/trade."""
from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from traider.api.routers.prefs import load_prefs, update_prefs
from traider.data.runtime_state import (
    LIQUID_UNIVERSE,
    SPECULATE_UNIVERSE,
    data_root,
    read_json_object,
    resolve_state_path,
    state_path,
    write_json_atomic,
)

router = APIRouter(prefix="/pipeline", tags=["pipeline"])
_selection_lock = threading.Lock()
_TICKER = re.compile(r"[A-Z0-9][A-Z0-9._-]{0,31}")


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
        description="Запрос клиента. Терминал сохраняет Alpha для исполнения сделок.",
    )


def _universe_info(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    tickers = payload.get("tickers") or []
    return {"path": str(path) if path.is_file() else None, "n": len(tickers), "tickers": tickers}


@router.get("/status")
def pipeline_status() -> dict[str, Any]:
    spec_path = resolve_state_path(SPECULATE_UNIVERSE)
    spec = read_json_object(spec_path)
    liquid_path = resolve_state_path(LIQUID_UNIVERSE)
    prefs = load_prefs()
    return {
        "ok": True,
        "speculate": {
            **_universe_info(spec_path, spec),
            "screen": (spec.get("screen") or [])[:40],
            "params": spec.get("params"),
        },
        "training_universe": _universe_info(liquid_path, read_json_object(liquid_path)),
        "trade_tickers": prefs.get("trade_tickers") or [],
        "default_signal": prefs.get("default_signal") or "alpha",
    }


@router.post("/screen")
def pipeline_screen(body: ScreenBody) -> dict[str, Any]:
    from traider.data.speculate_screen import build_and_save_speculate

    try:
        payload = build_and_save_speculate(
            data_root(),
            top_n=int(body.top_n),
            min_median_volume=float(body.min_median_volume),
            min_bars=int(body.min_bars),
            interval="1d" if body.interval == "1d" else "1h",
            min_valtoday=float(body.min_valtoday),
            force_board=bool(body.force_board),
            fetch_remote=True,
            also_liquid=False,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)[:400]) from e

    applied = body.apply and len(payload["tickers"]) >= 2
    if applied:
        pipeline_apply(ApplyBody(tickers=payload["tickers"]))

    return {"ok": True, **payload, "applied": applied}


@router.post("/apply")
def pipeline_apply(body: ApplyBody) -> dict[str, Any]:
    uniq = list(dict.fromkeys(t.strip().upper() for t in body.tickers if t.strip()))
    if len(uniq) < 2:
        raise HTTPException(status_code=400, detail="нужно ≥2 тикера")
    if any(not _TICKER.fullmatch(ticker) for ticker in uniq):
        raise HTTPException(status_code=400, detail="Некорректный тикер")

    patch: dict[str, Any] = {"trade_tickers": uniq}
    if body.also_watch:
        patch["watch_tickers"] = uniq[:12]

    prev = read_json_object(resolve_state_path(SPECULATE_UNIVERSE))
    by = {str(r["ticker"]).upper(): r for r in (prev.get("screen") or []) if isinstance(r, dict) and r.get("ticker")}
    screen = [by.get(t) or {"ticker": t, "score": None, "style": "speculative"} for t in uniq]
    payload = {
        "tickers": uniq,
        "n": len(uniq),
        "styles": {t: "speculative" for t in uniq},
        "screen": screen,
        "kind": "speculate",
        "source": "pipeline_apply",
    }
    with _selection_lock:
        write_json_atomic(state_path(LIQUID_UNIVERSE), payload)
        prefs = update_prefs(patch)
    return {
        "ok": True,
        "trade_tickers": uniq,
        "n": len(uniq),
        "default_signal": prefs["default_signal"],
    }
