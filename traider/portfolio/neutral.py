"""Market-neutral continuous allocator: w ∝ z(score) / σ."""
from __future__ import annotations

import numpy as np


def weights_z_over_sigma(
    scores: np.ndarray,
    vol: np.ndarray,
    *,
    gross: float = 1.0,
    max_name: float = 0.25,
    eps: float = 1e-8,
) -> np.ndarray:
    """Cross-sectionally demean scores, scale by vol, enforce sum(w)=0 and gross.

    Parameters
    ----------
    scores:
        Cross-sectional alpha scores (any scale).
    vol:
        Causal volatility / ATR fraction per name (positive).
    gross:
        Target sum(|w|).
    max_name:
        Per-name absolute weight cap before final gross rescale.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    v = np.asarray(vol, dtype=np.float64).reshape(-1)
    if s.shape != v.shape:
        raise ValueError("scores/vol shape mismatch")
    n = s.size
    if n == 0:
        return s
    if float(np.nanstd(s)) < eps:
        return np.zeros(n, dtype=np.float64)

    z = (s - float(np.nanmean(s))) / max(float(np.nanstd(s)), eps)
    inv_vol = 1.0 / np.clip(v, eps, None)
    raw = z * inv_vol
    raw = raw - float(np.nanmean(raw))  # enforce dollar neutrality before caps
    if float(np.nansum(np.abs(raw))) < eps:
        return np.zeros(n, dtype=np.float64)

    # Iterative cap / re-center / gross rescale (keeps |w_i| ≤ max_name).
    w = raw.copy()
    cap = abs(float(max_name))
    target_gross = float(gross)
    for _ in range(8):
        w = np.clip(w, -cap, cap)
        w = w - float(np.nanmean(w))
        g = float(np.nansum(np.abs(w)))
        if g < eps:
            return np.zeros(n, dtype=np.float64)
        w = w * (target_gross / g)
        if float(np.max(np.abs(w))) <= cap + 1e-12:
            break
    w = np.clip(w, -cap, cap)
    w = w - float(np.nanmean(w))
    g = float(np.nansum(np.abs(w)))
    if g < eps:
        return np.zeros(n, dtype=np.float64)
    return (w * (target_gross / g)).astype(np.float64)
