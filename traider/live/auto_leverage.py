"""Pick portfolio leverage for auto-trading from score edge + broker cap."""
from __future__ import annotations

from typing import Any

import numpy as np

# Дискретные ступени как в Live UI
LEV_GRID: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0)


def _cap_from_margin(margin: dict[str, Any] | None, hard_max: float) -> float:
    cap = float(hard_max)
    if not isinstance(margin, dict):
        return max(1.0, cap)
    for key in ("max_implied_leverage", "implied_max_leverage", "max_leverage"):
        raw = margin.get(key)
        try:
            v = float(raw)
        except (TypeError, ValueError):
            continue
        if np.isfinite(v) and v >= 1.0:
            cap = min(cap, v)
            break
    return max(1.0, cap)


def pick_auto_leverage(
    scores: np.ndarray | list[float],
    *,
    max_leverage: float = 5.0,
    margin: dict[str, Any] | None = None,
    prefs_default: float | None = None,
) -> dict[str, Any]:
    """Выбрать ×L по «убедительности» кросс-секции.

    scores: обычно [0,1] (0.5 = нейтрально). Для сырого Jev [-1,1]
    сначала приводим к той же шкале.
    """
    s = np.asarray(scores, dtype=np.float64)
    s = s[np.isfinite(s)]
    hard = max(1.0, float(max_leverage or 5.0))
    if prefs_default is not None:
        try:
            pd = float(prefs_default)
            # prefs.default_leverage > 1 → потолок авто-плеча
            if np.isfinite(pd) and pd > 1.0:
                hard = min(hard, pd)
        except (TypeError, ValueError):
            pass
    cap = _cap_from_margin(margin, hard)

    if s.size < 2:
        return {
            "leverage": 1.0,
            "cap": cap,
            "edge": 0.0,
            "dispersion": 0.0,
            "reason": "too_few_scores",
        }

    # Normalize Jev-ish [-1,1] → [0,1]
    if float(np.nanmin(s)) < -0.05 or float(np.nanmax(s)) > 1.05:
        s = 0.5 + 0.5 * np.clip(s, -1.0, 1.0)

    edge = float(np.mean(np.abs(s - 0.5)))
    dispersion = float(np.std(s))
    # Top-vs-bottom gap: clearer book → more leverage
    order = np.sort(s)
    k = max(1, min(3, s.size // 3 or 1))
    gap = float(np.mean(order[-k:]) - np.mean(order[:k])) if s.size >= 2 else 0.0

    # Thresholds tuned for typical calibrated scores
    if edge < 0.06 and gap < 0.10:
        raw = 1.0
        reason = "flat_cross_section"
    elif edge < 0.10 or gap < 0.15:
        raw = 2.0
        reason = "mild_edge"
    elif edge < 0.16 or gap < 0.25:
        raw = 3.0
        reason = "solid_edge"
    else:
        raw = 5.0
        reason = "strong_edge"
        # High dispersion without gap → don't max out
        if dispersion > 0.22 and gap < 0.30:
            raw = 3.0
            reason = "strong_but_noisy"

    allowed = [L for L in LEV_GRID if L <= cap + 1e-9]
    if not allowed:
        allowed = [1.0]
    chosen = max((L for L in allowed if L <= raw + 1e-9), default=allowed[0])
    # Prefer stepping down to nearest grid ≤ raw
    for L in reversed(allowed):
        if L <= raw + 1e-9:
            chosen = L
            break

    return {
        "leverage": float(chosen),
        "cap": float(cap),
        "raw": float(raw),
        "edge": round(edge, 4),
        "gap": round(gap, 4),
        "dispersion": round(dispersion, 4),
        "reason": reason,
        "grid": list(allowed),
    }
