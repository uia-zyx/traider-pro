from __future__ import annotations

from fastapi import APIRouter

from traider import __version__

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict:
    return {"ok": True, "version": __version__}
