"""Monte Carlo leverage sizing from a list of trade returns."""
from __future__ import annotations

from typing import Any

import numpy as np


def suggest_leverage(
    trade_rets: np.ndarray | list[float],
    *,
    n_paths: int = 5_000,
    max_leverage: float = 5.0,
    dd_limit: float = 0.50,
    dd_prob_max: float = 0.12,
    seed: int = 42,
) -> dict[str, Any]:
    """Find max leverage L where P(maxDD >= dd_limit) <= dd_prob_max on shuffled paths."""
    r = np.asarray(trade_rets, dtype=np.float64)
    r = r[np.isfinite(r)]
    if r.size < 30:
        return {
            "leverage": 1.0,
            "n_trades": int(r.size),
            "reason": "too_few_trades",
            "p_dd50": 1.0,
        }
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.5, max_leverage, 19)
    chosen = 1.0
    report: list[dict[str, float]] = []
    for L in grid:
        hits = 0
        cagrs = []
        for _ in range(n_paths):
            path = rng.choice(r, size=r.size, replace=True) * float(L)
            eq = np.cumprod(1.0 + path)
            if np.any(eq <= 0):
                hits += 1
                cagrs.append(-1.0)
                continue
            peak = np.maximum.accumulate(eq)
            dd = float((eq / peak - 1.0).min())
            if dd <= -dd_limit:
                hits += 1
            cagrs.append(float(eq[-1] - 1.0))
        p = hits / n_paths
        report.append(
            {
                "leverage": float(L),
                "p_dd50": float(p),
                "median_path_ret": float(np.median(cagrs)),
            }
        )
        if p <= dd_prob_max:
            chosen = float(L)
    best = next(x for x in report if abs(x["leverage"] - chosen) < 1e-9)
    return {
        "leverage": chosen,
        "n_trades": int(r.size),
        "p_dd50": best["p_dd50"],
        "median_path_ret": best["median_path_ret"],
        "dd_limit": dd_limit,
        "dd_prob_max": dd_prob_max,
        "grid": report,
    }
