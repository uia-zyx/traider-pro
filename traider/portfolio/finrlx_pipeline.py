"""FinRL-X-inspired weight-centric pipeline: select → allocate → time → risk.

Every stage returns / mutates a weight vector ``w`` (sum |w| ≈ gross).
Compatible with PortfolioEngine scores but keeps stages explicit for research.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from traider.alpha.meta_label import meta_size_multiplier
from traider.portfolio.hrp import hrp_long_short_from_scores
from traider.portfolio.neutral import weights_z_over_sigma


@dataclass
class FinRLXConfig:
    topk_long: int = 4
    topk_short: int = 4
    gross: float = 1.0
    max_name: float = 0.25
    alloc: str = "z_sigma"  # z_sigma | equal | topk | hrp
    meta_enter_th: float = 0.65
    use_meta: bool = True
    # Timing: scale book by trend of equal-weight CS return (causal proxy)
    timing_ema: int = 20
    timing_floor: float = 0.45
    # Risk overlay: cut gross when cross-sectional rvol high
    rvol_cap: float = 2.0
    rvol_cut: float = 0.5
    # Diagonal vol proxy for HRP when full cov unavailable
    hrp_corr: float = 0.3


def select_topk_mask(scores: np.ndarray, *, k_long: int, k_short: int) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    n = s.size
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask
    order = np.argsort(s)
    shorts = order[: max(0, min(k_short, n))]
    longs = order[::-1][: max(0, min(k_long, n))]
    mask[longs] = True
    mask[shorts] = True
    return mask


def allocate(
    scores: np.ndarray,
    vol: np.ndarray,
    mask: np.ndarray,
    *,
    cfg: FinRLXConfig,
) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64).copy()
    v = np.asarray(vol, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    s = np.where(m, s, np.nanmean(s) if np.isfinite(s).any() else 0.5)
    if cfg.alloc == "equal":
        w = np.zeros_like(s)
        longs = m & (s >= np.nanmedian(s))
        shorts = m & ~longs
        nl, ns = int(longs.sum()), int(shorts.sum())
        if nl:
            w[longs] = cfg.gross / (2 * nl) if ns else cfg.gross / nl
        if ns:
            w[shorts] = -cfg.gross / (2 * ns) if nl else -cfg.gross / ns
        return w
    if cfg.alloc == "topk":
        w = np.zeros_like(s)
        order = np.argsort(s)
        shorts = order[: cfg.topk_short]
        longs = order[::-1][: cfg.topk_long]
        if cfg.topk_long:
            w[longs] = cfg.gross / (2 * max(cfg.topk_long, 1))
        if cfg.topk_short:
            w[shorts] = -cfg.gross / (2 * max(cfg.topk_short, 1))
        return w
    if cfg.alloc == "hrp":
        # Constant-correlation cov from ATR vols (research-grade when no returns cov)
        vol = np.clip(v, 1e-6, None)
        corr = float(np.clip(cfg.hrp_corr, 0.0, 0.95))
        cov = np.outer(vol, vol) * corr
        np.fill_diagonal(cov, vol * vol)
        return hrp_long_short_from_scores(
            s,
            cov,
            gross=cfg.gross,
            k_long=cfg.topk_long,
            k_short=cfg.topk_short if np.any(m) else 0,
        )
    # default z_sigma on selected names only
    s2 = s.copy()
    s2[~m] = float(np.nanmean(s2[m])) if m.any() else 0.5
    w = weights_z_over_sigma(s2, v, gross=cfg.gross, max_name=cfg.max_name)
    w[~m] = 0.0
    g = float(np.sum(np.abs(w)))
    if g > 1e-12:
        w *= cfg.gross / g
    return w


def apply_meta(w: np.ndarray, meta_proba: np.ndarray | None, *, cfg: FinRLXConfig) -> np.ndarray:
    if not cfg.use_meta or meta_proba is None:
        return w
    mult = meta_size_multiplier(meta_proba, enter_th=cfg.meta_enter_th)
    out = w * mult
    g = float(np.sum(np.abs(out)))
    if g > 1e-12:
        out *= float(np.sum(np.abs(w))) / g
    return out


def apply_timing(w: np.ndarray, cs_ret_ema: float, *, cfg: FinRLXConfig) -> np.ndarray:
    """Scale gross exposure by slow CS momentum (bull → full, bear → floor)."""
    # map ema return to [floor, 1]
    scale = float(np.clip(0.5 + 20.0 * cs_ret_ema, cfg.timing_floor, 1.0))
    return w * scale


def apply_risk(w: np.ndarray, max_rvol: float, *, cfg: FinRLXConfig) -> np.ndarray:
    if max_rvol > cfg.rvol_cap:
        return w * cfg.rvol_cut
    return w


def pipeline_weights(
    scores: np.ndarray,
    vol: np.ndarray,
    *,
    meta_proba: np.ndarray | None = None,
    cs_ret_ema: float = 0.0,
    max_rvol: float = 1.0,
    cfg: FinRLXConfig | None = None,
) -> np.ndarray:
    cfg = cfg or FinRLXConfig()
    mask = select_topk_mask(scores, k_long=cfg.topk_long, k_short=cfg.topk_short)
    w = allocate(scores, vol, mask, cfg=cfg)
    w = apply_meta(w, meta_proba, cfg=cfg)
    w = apply_timing(w, cs_ret_ema, cfg=cfg)
    w = apply_risk(w, max_rvol, cfg=cfg)
    return w.astype(np.float64)
