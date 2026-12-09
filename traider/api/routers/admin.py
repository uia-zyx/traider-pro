from __future__ import annotations

import os
import platform
import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from traider.api.deps import checkpoint_dir, data_dir, get_job_manager
from traider.api.secrets_store import (
    get_secret,
    load_secrets,
    paths_overview,
    save_secrets,
    secrets_overview,
    secrets_path,
)
router = APIRouter(prefix="/admin", tags=["admin"])


def _hardware_info() -> dict[str, Any]:
    try:
        import torch

        cuda = bool(torch.cuda.is_available())
        return {
            "cuda_available": cuda,
            "cuda_device_count": int(torch.cuda.device_count()) if cuda else 0,
            "cuda_name": torch.cuda.get_device_name(0) if cuda else None,
            "default_device": "cuda" if cuda else "cpu",
        }
    except Exception:
        return {
            "cuda_available": False,
            "cuda_device_count": 0,
            "cuda_name": None,
            "default_device": "cpu",
        }


def _check_admin(x_admin_token: str | None) -> None:
    expected = get_secret("ADMIN_TOKEN") or os.environ.get("ADMIN_TOKEN") or ""
    if not expected:
        return  # открытая админка, если пароль не задан
    if not x_admin_token or x_admin_token.strip() != expected.strip():
        raise HTTPException(status_code=401, detail="Нужен заголовок X-Admin-Token")


class SecretUpdate(BaseModel):
    values: dict[str, str | None] = Field(default_factory=dict)


@router.get("/overview")
def overview(x_admin_token: str | None = Header(default=None)) -> dict[str, Any]:
    _check_admin(x_admin_token)
    hw = _hardware_info()
    jobs = get_job_manager()
    active = jobs.active_job()

    models_n = 0
    try:
        models_n = len(list(checkpoint_dir().rglob("*.joblib")))
    except Exception:
        pass
    tickers_n = 0
    try:
        tickers_n = len(list(data_dir().rglob("*.parquet"))) + len(list(data_dir().rglob("*.csv")))
    except Exception:
        pass

    live: dict[str, Any] = {}
    try:
        from traider.broker.bcs import get_live_session

        live = get_live_session().status()
    except Exception as e:
        live = {"error": str(e)}

    return {
        "app": {
            "name": "Traider",
            "api_version": "0.4.0",
            "mode": "alpha_portfolio",
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "pid": os.getpid(),
        },
        "hardware": {
            **hw,
            "resolved_auto": hw.get("default_device"),
        },
        "paths": paths_overview(),
        "secrets": secrets_overview(),
        "secrets_file": str(secrets_path()),
        "counts": {
            "models_alpha": models_n,
            "data_files": tickers_n,
            "jobs_listed": len(jobs.list_jobs(20)),
        },
        "job": active.to_dict() if active else None,
        "live": live,
        "endpoints": {
            "bcs_http": "https://be.broker.ru",
            "bcs_ws": "wss://ws.broker.ru/trade-api-market-data-connector/api/v1/market-data/ws",
            "bcs_docs": "https://trade-api.bcs.ru",
            "bcspy": "https://github.com/cia76/BCSPy",
        },
        "admin_protected": bool(get_secret("ADMIN_TOKEN") or os.environ.get("ADMIN_TOKEN")),
    }


@router.get("/secrets")
def list_secrets(x_admin_token: str | None = Header(default=None)) -> dict[str, Any]:
    _check_admin(x_admin_token)
    return {
        "file": str(secrets_path()),
        "items": secrets_overview(),
        "raw_keys": sorted(load_secrets().keys()),
    }


@router.put("/secrets")
def update_secrets(
    body: SecretUpdate,
    x_admin_token: str | None = Header(default=None),
) -> dict[str, Any]:
    _check_admin(x_admin_token)
    if not body.values:
        raise HTTPException(status_code=400, detail="values пустой")
    saved = save_secrets(body.values)
    # подтянуть BCS клиент, если обновили токен
    if any(k.startswith("BCS_") for k in body.values):
        try:
            from traider.broker.bcs import get_live_session

            sess = get_live_session()
            if "BCS_REFRESH_TOKEN" in body.values and body.values["BCS_REFRESH_TOKEN"]:
                sess.client.refresh_token = str(body.values["BCS_REFRESH_TOKEN"]).strip()
                sess.client.access_token = None
            if "BCS_CLIENT_ID" in body.values and body.values["BCS_CLIENT_ID"]:
                sess.client.client_id = str(body.values["BCS_CLIENT_ID"]).strip()
        except Exception:
            pass
    return {"ok": True, "file": str(secrets_path()), "items": secrets_overview(), "keys": sorted(saved.keys())}


@router.get("/env")
def list_env(x_admin_token: str | None = Header(default=None)) -> dict[str, Any]:
    """Безопасный снимок env: только TRAIDER/BCS/DATA/API/CHECKPOINT/LOG/CUDA/NVIDIA."""
    _check_admin(x_admin_token)
    prefixes = (
        "TRAIDER_",
        "BCS_",
        "DATA_",
        "API_",
        "CHECKPOINT_",
        "LOG_",
        "CUDA_",
        "NVIDIA_",
        "APP_",
        "PYTHON",
    )
    rows = []
    for k, v in sorted(os.environ.items()):
        if not any(k.startswith(p) or k == p.rstrip("_") for p in prefixes):
            continue
        secretish = "TOKEN" in k or "SECRET" in k or "PASSWORD" in k or "KEY" in k
        rows.append(
            {
                "key": k,
                "value": ("***" if secretish and v else v) if not secretish else (
                    f"{v[:4]}…{v[-4:]}" if v and len(v) > 8 else ("***" if v else "")
                ),
                "secret": secretish,
            }
        )
    return {"items": rows}
