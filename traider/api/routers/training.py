"""Catalog of training algorithms available to the backend."""
from fastapi import APIRouter, HTTPException

from traider.sdk.application import ARCHIVED_ALGORITHM_IDS, BUILTIN_IDS, application_pipeline

router = APIRouter(prefix="/training", tags=["training"])


@router.get("/algorithms")
def training_algorithms() -> dict:
    try:
        catalog = application_pipeline().catalog()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"algorithms": [
        {**item, "builtin": item["id"] in BUILTIN_IDS}
        for item in catalog if item["id"] not in ARCHIVED_ALGORITHM_IDS
    ]}
