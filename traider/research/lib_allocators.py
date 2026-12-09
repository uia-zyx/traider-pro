"""Library-style portfolio allocators (sklearn LedoitWolf / risk parity / inv-vol)."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.covariance import LedoitWolf


def _sanitize(w: np.ndarray, max_w: float) -> np.ndarray:
    if not 0.0 <= max_w <= 1.0:
        raise ValueError("max_w must be between zero and one")
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    gross = np.abs(w).sum()
    if gross > 1e-12:
        w = w / gross
    # Residual capital remains unallocated when the active set cannot absorb it.
    return np.clip(w, -max_w, max_w).astype(np.float64)


def scores_to_signed_topk(scores: np.ndarray, k: int) -> np.ndarray:
    valid = np.flatnonzero(np.isfinite(scores))
    w = np.zeros(len(scores), dtype=np.float64)
    if valid.size < 2:
        return w
    k = max(1, min(k, valid.size // 2))
    center = np.median(scores[valid])
    for sign in (-1, 1):
        advantage = sign * (scores[valid] - center)
        order = np.argsort(-advantage, kind="stable")
        chosen = order[:k][advantage[order[:k]] > 0]
        if order.size > k and advantage[order[k - 1]] == advantage[order[k]]:
            chosen = chosen[advantage[chosen] > advantage[order[k]]]
        if chosen.size:
            w[valid[chosen]] = sign / chosen.size
    return w


def alloc_inv_vol(
    scores: np.ndarray,
    rets_window: np.ndarray,
    *,
    k: int = 3,
    max_w: float = 0.25,
) -> np.ndarray:
    """Inverse-volatility weights on top-k long/short by score."""
    side = scores_to_signed_topk(scores, k)
    vol = np.nanstd(rets_window, axis=0)
    raw = np.divide(np.sign(side), vol, out=np.zeros_like(side), where=vol >= 1e-8)
    return _sanitize(raw, max_w)


def alloc_min_var(
    scores: np.ndarray,
    rets_window: np.ndarray,
    *,
    k: int = 3,
    max_w: float = 0.25,
) -> np.ndarray:
    """Ledoit-Wolf min-variance on selected names, signed by score side."""
    side = scores_to_signed_topk(scores, k)
    active = np.where(side != 0)[0]
    if len(active) < 2:
        return _sanitize(side, max_w)
    X = np.nan_to_num(rets_window[:, active], nan=0.0) * np.sign(side[active])
    try:
        cov = LedoitWolf().fit(X).covariance_
        ones = np.ones(len(active))
        inv = np.linalg.pinv(cov)
        wv = np.maximum(0.0, inv @ ones)
        w = np.zeros(len(scores))
        # apply sign of side
        w[active] = wv * np.sign(side[active])
        return _sanitize(w, max_w)
    except Exception:
        return _sanitize(side, max_w)


def alloc_risk_parity(
    scores: np.ndarray,
    rets_window: np.ndarray,
    *,
    k: int = 3,
    max_w: float = 0.25,
    n_iter: int = 40,
) -> np.ndarray:
    """Simple iterative risk-parity on active names, signed by score."""
    side = scores_to_signed_topk(scores, k)
    active = np.where(side != 0)[0]
    if len(active) < 2:
        return _sanitize(side, max_w)
    X = np.nan_to_num(rets_window[:, active], nan=0.0) * np.sign(side[active])
    try:
        cov = LedoitWolf().fit(X).covariance_
    except Exception:
        cov = np.cov(X, rowvar=False)
        cov = np.atleast_2d(cov)
    n = len(active)
    diag = np.maximum(np.diag(cov), 1e-12)
    if not np.isfinite(cov).all():
        return _sanitize(side, max_w)
    # Positive risk-budget weights solve the quadratic minus a log barrier.
    # Updating each coordinate keeps magnitudes positive even when correlations
    # make a trial portfolio's marginal risk negative.
    scale = float(diag.max())
    cov = cov / scale
    diag = diag / scale
    np.fill_diagonal(cov, diag)
    w = 1.0 / np.sqrt(diag * n)
    for _ in range(n_iter):
        for i in range(n):
            var = diag[i]
            cross = float(cov[i] @ w - var * w[i])
            discriminant = np.sqrt(cross * cross + 4.0 * var / n)
            w[i] = (discriminant - cross) / (2.0 * var)
    out = np.zeros(len(scores))
    out[active] = w * np.sign(side[active])
    return _sanitize(out, max_w)


def alloc_equal(scores: np.ndarray, *, k: int = 3, max_w: float = 0.25) -> np.ndarray:
    return _sanitize(scores_to_signed_topk(scores, k), max_w)


ALLOC_CATALOG: dict[str, dict[str, Any]] = {
    "inv_vol": {"needs_rets": True},
    "min_var": {"needs_rets": True},
    "risk_parity": {"needs_rets": True},
    "equal": {"needs_rets": False},
    "engine_topk": {"needs_rets": False, "engine": "topk"},
    "engine_z_sigma": {"needs_rets": False, "engine": "z_sigma"},
    "engine_finrlx": {"needs_rets": False, "engine": "finrlx"},
    "finrlx_hrp": {"needs_rets": False, "finrlx": "hrp"},
    "finrlx_z_sigma": {"needs_rets": False, "finrlx": "z_sigma"},
}


def allocate(
    name: str,
    scores: np.ndarray,
    rets_window: np.ndarray | None,
    *,
    k: int = 3,
    max_w: float = 0.25,
) -> np.ndarray:
    if name == "inv_vol":
        assert rets_window is not None
        return alloc_inv_vol(scores, rets_window, k=k, max_w=max_w)
    if name == "min_var":
        assert rets_window is not None
        return alloc_min_var(scores, rets_window, k=k, max_w=max_w)
    if name == "risk_parity":
        assert rets_window is not None
        return alloc_risk_parity(scores, rets_window, k=k, max_w=max_w)
    if name == "equal":
        return alloc_equal(scores, k=k, max_w=max_w)
    raise KeyError(name)
