"""Chronological equal-risk blend of aligned trend and alpha sleeve returns."""
from __future__ import annotations

from typing import Any

import numpy as np

from traider.eval.metrics import sharpe_from_returns


def equal_risk_blend_rets(
    alpha_rets: list[float],
    trend_rets: list[float],
    *,
    eps: float = 1e-8,
    periods_per_year: float = 12.0,
    lookback_periods: int = 12,
    min_history: int = 3,
    max_sleeve_weight: float = 0.8,
) -> dict[str, Any]:
    """Allocate each period using only sleeve returns known before it starts."""
    a = np.asarray(alpha_rets, dtype=np.float64)
    t = np.asarray(trend_rets, dtype=np.float64)
    if a.ndim != 1 or a.shape != t.shape or a.size == 0:
        raise ValueError("alpha/trend length mismatch")
    if not np.isfinite(a).all() or not np.isfinite(t).all():
        raise ValueError("blend requires finite returns from both sleeves")
    if (
        not 2 <= min_history <= lookback_periods
        or not 0.5 <= max_sleeve_weight < 1.0
        or not np.isfinite(periods_per_year) or periods_per_year <= 0.0
        or not np.isfinite(eps) or eps <= 0.0
    ):
        raise ValueError("invalid blend history, volatility floor, weight cap or annualization")
    alpha_weights = np.full(a.size, 0.5)
    for i in range(min_history, a.size):
        start = max(0, i - lookback_periods)
        va = float(a[start:i].std(ddof=1))
        vt = float(t[start:i].std(ddof=1))
        if min(va, vt) > eps:
            # Inverse volatility normalized across the two sleeves.
            alpha_weights[i] = np.clip(vt / (vt + va), 1.0 - max_sleeve_weight, max_sleeve_weight)

    trend_weights = 1.0 - alpha_weights
    blend = alpha_weights * a + trend_weights * t
    return {
        "w_alpha": float(alpha_weights[-1]),
        "w_trend": float(trend_weights[-1]),
        "alpha_weights": alpha_weights.tolist(),
        "trend_weights": trend_weights.tolist(),
        "mean_ret": float(np.mean(blend)),
        "mean_sharpe": sharpe_from_returns(blend, periods_per_year=periods_per_year),
        "frac_positive": float(np.mean(blend > 0)),
        "n": int(a.size),
        "rets": blend.tolist(),
    }
