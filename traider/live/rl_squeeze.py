"""Squeeze juice from RL runs: pick best, persist best/recipe, ready for trade/backtest."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from traider.logutil import get_logger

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


def _score_key(m: dict[str, Any]) -> tuple[float, float, float]:
    h = m.get("holdout") if isinstance(m.get("holdout"), dict) else {}
    sharpe = float(h.get("sharpe") or m.get("sharpe") or m.get("val_sharpe") or -9)
    ret = float(h.get("ret") or m.get("ret") or m.get("ann_ret") or -9)
    dd = float(h.get("max_dd") or m.get("max_dd") or 0)
    # prefer high sharpe/ret, milder DD (less negative better → use -abs)
    return (sharpe, ret, -abs(dd))


def resolve_best_rl() -> dict[str, Any] | None:
    lb = _leaderboard()
    best = lb.get("best")
    if isinstance(best, dict) and (best.get("policy") or best.get("run_id")):
        return best
    models = [m for m in (lb.get("models") or []) if isinstance(m, dict)]
    if models:
        ranked = sorted(models, key=_score_key, reverse=True)
        return ranked[0]
    zips = sorted((_ckpt() / "rl").glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not zips:
        return None
    return {"policy": str(zips[0]), "agent": zips[0].stem, "source": "newest_zip"}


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
                "label": "Своя (α + RL веса)",
                "trade": {
                    "signal": "alpha",
                    "weight_mode": "finrlx",
                    "model": alphas[0]["id"] if alphas else None,
                    "note": "RL zip не скорит сам — нужен α-checkpoint; режим RL (finrlx).",
                },
            },
        ],
        "rl_best": best,
        "alpha_candidates": alphas,
        "trade_hints": {
            "alpha_mode": "finrlx",
            "note": "После RL: Своя+finrlx+α checkpoint или backtest_rl offline.",
        },
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def _top_models(n: int = 10) -> list[dict[str, Any]]:
    lb = _leaderboard()
    models = [m for m in (lb.get("models") or []) if isinstance(m, dict)]
    if not models:
        return []
    return sorted(models, key=_score_key, reverse=True)[:n]


def squeeze_summary(*, prefer_signal: str = "alpha") -> dict[str, Any]:
    """Full post-RL juice: best pointer, recipe, top board, next actions."""
    best = resolve_best_rl()
    if not best:
        return {
            "ok": False,
            "error": "нет RL-моделей в checkpoints/rl — сначала обучите RL",
            "best": None,
        }
    best_path = write_best_pointer(best)
    recipe = write_trade_recipe(best, prefer_signal=prefer_signal)
    lb = _leaderboard()
    top = _top_models(10)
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
            "Торговля → Своя → режим RL (finrlx) + α-checkpoint (не .zip)",
            "Офлайн: job backtest_rl на best.policy / checkpoints/rl/best.json",
        ],
    }
