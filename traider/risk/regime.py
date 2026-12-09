"""Causal market regime → fraction of capital allowed to be invested."""
from __future__ import annotations

import numpy as np


def regime_capital_fraction(
    *,
    breadth_pos: float,
    median_short_mom: float,
    max_rvol: float,
    mean_htf: float,
    mean_adx: float,
) -> float:
    """Return investable fraction in [0, 1].

    High breadth + positive HTF + elevated but not chaotic vol → risk-on.
    """
    score = 0.0
    score += 0.35 * (float(breadth_pos) - 0.5) * 2.0
    score += 0.25 * float(np.clip(median_short_mom / 0.015, -1.0, 1.0))
    score += 0.20 * float(np.clip(mean_htf, -1.0, 1.0))
    score += 0.10 * float(np.clip((mean_adx - 0.2) / 0.3, -1.0, 1.0))
    # Prefer some expansion, punish extreme chaos
    score += 0.10 * float(np.clip((max_rvol - 1.0) / 1.5, 0.0, 1.0))
    if max_rvol > 4.0:
        score -= 0.25
    # Map score[-1,1] → capital fraction with cash floor
    frac = 0.15 + 0.85 * (0.5 * (float(np.clip(score, -1.0, 1.0)) + 1.0))
    return float(np.clip(frac, 0.0, 1.0))
