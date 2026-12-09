"""Lab training-quality endpoints (alpha / nested WF)."""
from __future__ import annotations

from fastapi import APIRouter

from traider.api.lab_quality import load_lab_quality

router = APIRouter(prefix="/lab", tags=["lab"])


@router.get("/quality")
def lab_quality() -> dict:
    """Latest nested-WF + model meta for Lab charts / readiness gauge."""
    return load_lab_quality()
