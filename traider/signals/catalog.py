"""Selectable trade signals exposed to API / UI."""
from __future__ import annotations

from typing import Any

SIGNAL_CATALOG: dict[str, dict[str, Any]] = {
    "alpha": {
        "id": "alpha",
        "label": "Своя модель",
        "kind": "alpha",
        "family": None,
        "description": "Ваш загруженный LightGBM/sklearn checkpoint",
        "default_portfolio": {
            "weight_mode": "z_sigma",
            "topk_long": 2,
            "topk_short": 2,
            "rebalance_every": 80,
            "rebalance_offset": 68,
            "use_meta_size": True,
            "meta_enter_th": 0.75,
            "min_score": 0.65,
            "sticky": True,
            "max_w": 0.55,
            "allow_short": True,
            "ignore_regime": True,
            "rank_mode": True,
            "weight_eps": 0.12,
            "fee_rate": 0.0003,
            "slippage": 0.0,
            "leverage": 22.0,
        },
        "fit": {},
    },
    "note_torch": {
        "id": "note_torch",
        "label": "Умная модель",
        "kind": "policy",
        "family": "note",
        "description": "Обучение в два шага: сначала максимум дохода, потом защита депозита",
        "default_portfolio": {
            "weight_mode": "topk",
            "topk_long": 2,
            "topk_short": 2,
            "rebalance_every": 54,
            "rebalance_offset": 0,
            "use_meta_size": False,
            "min_score": 0.15,
            "sticky": True,
            "max_w": 0.45,
            "allow_short": True,
            "ignore_regime": True,
            "rank_mode": False,
            "equal_weight": True,
            "weight_eps": 0.05,
            "fee_rate": 0.0004,
            "slippage": 0.0008,
            "leverage": 1.0,
        },
        "fit": {},
        "checkpoint": "checkpoints/note_torch/best.pt",
    },
}


def list_signals() -> list[dict[str, Any]]:
    return [dict(v) for v in SIGNAL_CATALOG.values()]


def get_signal(signal_id: str | None) -> dict[str, Any]:
    sid = (signal_id or "alpha").strip()
    if sid not in SIGNAL_CATALOG:
        raise KeyError(f"unknown signal: {sid}")
    return dict(SIGNAL_CATALOG[sid])
