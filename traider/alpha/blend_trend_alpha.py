"""Equal-risk blend of trend ensemble path and alpha z_sigma monthly returns."""
from __future__ import annotations

from typing import Any

import numpy as np


def equal_risk_blend_rets(
    alpha_rets: list[float],
    trend_rets: list[float],
    *,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Blend two aligned monthly return series to equal realized vol contribution."""
    a = np.asarray(alpha_rets, dtype=np.float64)
    t = np.asarray(trend_rets, dtype=np.float64)
    if a.shape != t.shape or a.size == 0:
        raise ValueError("alpha/trend length mismatch")
    sa = float(np.std(a)) + eps
    st = float(np.std(t)) + eps
    # Inverse-vol weights, renormalized to sum 1
    wa = (1.0 / sa)
    wt = (1.0 / st)
    s = wa + wt
    wa, wt = wa / s, wt / s
    blend = wa * a + wt * t
    sharpe = float(np.mean(blend) / (np.std(blend) + eps) * np.sqrt(12.0))
    return {
        "w_alpha": wa,
        "w_trend": wt,
        "mean_ret": float(np.mean(blend)),
        "mean_sharpe": sharpe,
        "frac_positive": float(np.mean(blend > 0)),
        "n": int(a.size),
        "rets": blend.tolist(),
    }
