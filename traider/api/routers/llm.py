"""LLM advisor endpoints."""
from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from traider.llm.assess import assess_ticker, llm_status

router = APIRouter(prefix="/llm", tags=["llm"])


class AssessBody(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=16)
    # MOEX codes: 30/60/4/24/7/31 (60 = 1 час, не «≤31»)
    interval: int = Field(default=30, ge=1, le=60)
    price: float | None = None
    alpha_score: float | None = Field(default=None, ge=0.0, le=1.0)
    bar_time: int | None = None
    mode: Literal["advisor", "trade"] = "advisor"
    provider: Literal["auto", "openai-compat", "heuristic"] = "auto"


@router.get("/status")
def status() -> dict[str, Any]:
    return llm_status()


@router.post("/assess")
def assess(body: AssessBody) -> dict[str, Any]:
    return assess_ticker(
        ticker=body.ticker,
        interval=body.interval,
        price=body.price,
        alpha_score=body.alpha_score,
        bar_time=body.bar_time,
        mode=body.mode,
        provider=body.provider,
    )
