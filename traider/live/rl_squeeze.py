"""Squeeze juice from RL runs: pick best, persist best/recipe, ready for trade/backtest."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from traider.logutil import get_logger
from traider.rl.selection import finite_metric, passes_val_filter, val_rank_key

log = get_logger("traider.live.rl_squeeze")


def _ckpt() -> Path:
    return Path(os.environ.get("CHECKPOINT_DIR", "checkpoints"))


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _leaderboard() -> dict[str, Any]:
    path = _ckpt() / "rl" / "leaderboard.json"
    if not path.exists():
        return {"ok": True, "models": [], "best": None}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"ok": False, "models": [], "best": None}


def _has_policy(row: Any) -> bool:
    if not isinstance(row, dict):
        return False
    policy = row.get("policy")
    return isinstance(policy, str) and Path(policy).suffix == ".zip" and Path(policy).is_file()


def resolve_best_rl() -> dict[str, Any] | None:
    lb = _leaderboard()
    if not lb.get("ok"):
        return None
    if lb.get("selection") == "validation_only":
        best = lb.get("best_policy")
        if _has_policy(best) and passes_val_filter(best):
            return best
    else:
        # Prior sweeps persisted their own validation-ranked winner.
        best = lb.get("best")
        if _has_policy(best):
            return best
    return next((row for row in _ranked_models(lb) if _has_policy(row) and passes_val_filter(row)), None)


def write_best_pointer(best: dict[str, Any]) -> Path:
    """Overwrite checkpoints/rl/best.json so backtest_rl / trade defaults hit the juice."""
    out = _ckpt() / "rl" / "best.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {**best, "squeezed_at": _utc()}
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def write_trade_recipe(best: dict[str, Any], *, prefer_signal: str = "alpha") -> Path:
    """Persist a trade-ready recipe after RL squeeze for UI/prefs."""
    out = _ckpt() / "rl" / "squeeze_recipe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    alpha_dir = _ckpt() / "alpha"
    alphas: list[dict[str, str]] = []
    if alpha_dir.exists():
        for p in sorted(alpha_dir.glob("*.joblib"), key=lambda x: x.stat().st_mtime, reverse=True)[:8]:
            alphas.append({"id": f"alpha/{p.name}", "path": str(p), "name": p.stem})
    payload = {
        "ok": True,
        "created_at": _utc(),
        "prefer_signal": prefer_signal,
        "algorithms": [
            {
                "id": "alpha",
                "label": "Alpha + FinRL-X",
                "trade": {
                    "signal": "alpha",
                    "weight_mode": "finrlx",
                    "model": alphas[0]["id"] if alphas else None,
                    "note": "FinRL-X распределяет веса по сигналам alpha-модели. RL-политика .zip используется для отдельного бэктеста.",
                },
            },
        ],
        "rl_best": best,
        "alpha_candidates": alphas,
        "trade_hints": {
            "alpha_mode": "finrlx",
            "note": "Для FinRL-X выберите alpha-модель. Для RL-политики запустите отдельный бэктест.",
        },
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def _ranked_models(lb: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [
        row for row in (lb.get("models") or [])
        if isinstance(row, dict) and finite_metric(row.get("val_sharpe"))
    ]
    return sorted(rows, key=val_rank_key, reverse=True)


def squeeze_summary(*, prefer_signal: str = "alpha") -> dict[str, Any]:
    """Full post-RL juice: best pointer, recipe, top board, next actions."""
    best = resolve_best_rl()
    if not best:
        return {
            "ok": False,
            "error": "Нет доступной RL-политики, прошедшей отбор на валидации",
            "best": None,
        }
    best_path = write_best_pointer(best)
    recipe = write_trade_recipe(best, prefer_signal=prefer_signal)
    lb = _leaderboard()
    top = _ranked_models(lb)[:10]
    portfolio = lb.get("portfolio") if isinstance(lb.get("portfolio"), dict) else None
    log.info(
        "rl squeeze ok best=%s policy=%s top=%s",
        best.get("run_id") or best.get("agent"),
        best.get("policy"),
        len(top),
    )
    return {
        "ok": True,
        "best": best,
        "best_path": str(best_path),
        "recipe_path": str(recipe),
        "recipe": json.loads(recipe.read_text(encoding="utf-8")),
        "portfolio": portfolio,
        "top_models": top,
        "n_models": int(lb.get("n_models") or len(lb.get("models") or []) or len(top)),
        "next_steps": [
            "Торговля → Alpha + FinRL-X → выберите alpha-модель",
            "Офлайн: job backtest_rl на best.policy / checkpoints/rl/best.json",
        ],
    }
