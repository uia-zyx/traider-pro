"""FinRL-X-inspired weight-centric pipeline: select → allocate → time → risk.

Every stage returns / mutates a weight vector ``w`` (sum |w| ≈ gross).
Compatible with PortfolioEngine scores but keeps stages explicit for research.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from traider.alpha.meta_label import meta_size_multiplier
from traider.portfolio.hrp import hrp_weights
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


def _select_sides(scores: np.ndarray, *, k_long: int, k_short: int) -> tuple[np.ndarray, np.ndarray]:
    finite = np.flatnonzero(np.isfinite(scores))
    ordered = finite[np.argsort(scores[finite], kind="stable")]
    n_long = min(max(0, k_long), len(ordered))
    n_short = min(max(0, k_short), len(ordered))
    if n_long and n_short and n_long + n_short > len(ordered):
        if len(ordered) == 1:
            return ordered[:0], ordered[:0]
        proportional_longs = round(len(ordered) * n_long / (n_long + n_short))
        n_long = min(n_long, len(ordered) - 1, max(1, proportional_longs, len(ordered) - n_short))
        n_short = len(ordered) - n_long
    longs = ordered[len(ordered) - n_long :]
    shorts = ordered[:n_short]
    return longs, shorts


def select_topk_mask(scores: np.ndarray, *, k_long: int, k_short: int) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    longs, shorts = _select_sides(s, k_long=k_long, k_short=k_short)
    mask = np.zeros(s.size, dtype=bool)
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
    s = np.asarray(scores, dtype=np.float64)
    v = np.asarray(vol, dtype=np.float64)
    m = np.asarray(mask, dtype=bool) & np.isfinite(s) & np.isfinite(v) & (v > 0.0)
    w = np.zeros_like(s)
    if not m.any():
        return w
    longs, shorts = _select_sides(np.where(m, s, np.nan), k_long=cfg.topk_long, k_short=cfg.topk_short)
    if cfg.alloc == "equal" and len(longs) and len(shorts):
        center = np.median(s[m])
        longs = longs[s[longs] > center]
        shorts = shorts[s[shorts] < center]
    if cfg.alloc in {"equal", "topk", "hrp"}:
        side_gross = cfg.gross / 2.0 if len(longs) and len(shorts) else cfg.gross
        for picks, sign in ((longs, 1.0), (shorts, -1.0)):
            if not len(picks):
                continue
            if cfg.alloc == "hrp":
                side_vol = v[picks]
                corr = float(np.clip(cfg.hrp_corr, 0.0, 0.95))
                cov = np.outer(side_vol, side_vol) * corr
                np.fill_diagonal(cov, side_vol * side_vol)
                w[picks] = sign * hrp_weights(cov, gross=side_gross)
            else:
                w[picks] = sign * side_gross / len(picks)
        return w

    if not len(longs) or not len(shorts):
        # A directional book should distribute only among its chosen names.
        picks = longs if len(longs) else shorts
        inverse_vol = 1.0 / v[picks]
        if len(picks):
            w[picks] = (1.0 if len(longs) else -1.0) * cfg.gross * inverse_vol / inverse_vol.sum()
        return w

    chosen = np.r_[longs, shorts]
    raw = weights_z_over_sigma(s[chosen], v[chosen], gross=cfg.gross, max_name=cfg.max_name)
    w[longs] = np.maximum(0.0, raw[:len(longs)])
    w[shorts] = np.minimum(0.0, raw[len(longs):])
    return w


def apply_meta(w: np.ndarray, meta_proba: np.ndarray | None, *, cfg: FinRLXConfig) -> np.ndarray:
    if not cfg.use_meta or meta_proba is None:
        return w
    return w * meta_size_multiplier(meta_proba, enter_th=cfg.meta_enter_th)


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
    s = np.asarray(scores, dtype=np.float64)
    v = np.asarray(vol, dtype=np.float64)
    eligible = np.isfinite(s) & np.isfinite(v) & (v > 0.0)
    if not eligible.any() or (eligible.sum() > 1 and np.ptp(s[eligible]) < 1e-8):
        return np.zeros_like(s)
    mask = select_topk_mask(np.where(eligible, s, np.nan), k_long=cfg.topk_long, k_short=cfg.topk_short)
    w = allocate(s, v, mask, cfg=cfg)
    w = apply_meta(w, meta_proba, cfg=cfg)
    w = apply_timing(w, cs_ret_ema, cfg=cfg)
    w = apply_risk(w, max_rvol, cfg=cfg)
    cap = abs(float(cfg.max_name))
    return np.clip(w, -cap, cap)
