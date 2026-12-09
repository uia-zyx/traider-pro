from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter

router = APIRouter(prefix="/meta", tags=["meta"])


@router.get("/package")
def package_info() -> dict:
    from traider import __version__

    return {
        "name": "traider",
        "version": __version__,
        "mode": "rank_alpha_z_sigma_blend",
        "rl": True,
        "lab_primary": "alpha_rank",
    }


@router.get("/rl-default")
def rl_default() -> dict:
    for name in (
        "configs/rl_top30.json",
        "configs/rl_top10.json",
        "configs/rl_sber.json",
    ):
        path = Path(name)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return {
        "tickers": [],
        "n_models": 10,
        "per_ticker_models": 3,
        "n_tickers": 30,
        "use_alpha": True,
        "val_months": 3,
    }


@router.get("/configs")
def list_configs() -> dict:
    root = Path("configs")
    items = []
    if root.exists():
        for p in sorted(root.glob("*.json")):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                raw = {}
            items.append({"id": p.stem, "file": p.name, "keys": list(raw.keys())[:20]})
    return {"configs": items}


@router.get("/portfolio-default")
def portfolio_default() -> dict:
    for name in ("configs/portfolio_paper.json", "configs/portfolio.json"):
        path = Path(name)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return {}


@router.get("/signals")
def list_trade_signals() -> dict:
    from traider.signals.catalog import list_signals

    items = [dict(s) for s in list_signals()]
    return {"signals": items, "default": "alpha"}


@router.get("/alpha-default")
def alpha_default() -> dict:
    path = Path("configs/alpha.json")
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
