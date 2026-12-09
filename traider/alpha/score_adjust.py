"""Causal score post-processing applied between the alpha model and PortfolioEngine.

All transforms act on a panel with a ``DatetimeIndex``, a ``ticker`` column and a raw ``score`` column
(plus ``atr_n`` for the ATR mode) and only use information available at or before each bar, so the same
function is valid for backtests (audit) and for the live scorer (tail of each ticker's feature frame).

The *level* of the score is preserved (``panel_mu`` = cross-sectional mean of the per-ticker EW means),
so the engine's absolute gates (``max_short_score`` / soft floor / ``enter_th``) keep their meaning.

Modes (``spec["mode"]``):

* ``none``  - identity.
* ``tdm``   - per-ticker demean: ``p - ewm_t(p)[t-1] + mean_t(ewm_t)``. Removes a persistent ticker bias so
              the cross-sectional ranking is driven by the *change* of the model's view of a name.
* ``tz``    - per-ticker z-score, rescaled to the panel's mean EW std.
* ``csdm``  - per-bar demean (rank-neutral; only re-bases the absolute gates to a bar-relative level).
* ``atr``   - shrink/expand the deviation from the panel level by ``atr_ref / atr`` (ATR-normalised rank).
* ``tdm_atr`` - ``tdm`` followed by ``atr``.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

MODES = ("none", "tdm", "tz", "csdm", "atr", "tdm_atr")


def _ew_stats(panel: pd.DataFrame, halflife: float) -> tuple[pd.Series, pd.Series]:
    """Per-ticker causal EW mean / std of ``score`` (shifted by one bar -> excludes the current bar)."""
    g = panel.groupby("ticker", sort=False)["score"]
    mu = g.transform(lambda s: s.ewm(halflife=halflife, min_periods=20).mean().shift(1))
    var = g.transform(lambda s: s.ewm(halflife=halflife, min_periods=20).var().shift(1))
    return mu, np.sqrt(var)


def adjust_scores(panel: pd.DataFrame, spec: dict[str, Any] | None) -> pd.Series:
    """Return adjusted scores aligned with ``panel`` rows (original index order kept)."""
    raw = panel["score"].astype(np.float64)
    mode = str((spec or {}).get("mode", "none") or "none")
    if mode == "none":
        return raw
    if mode not in MODES:
        raise ValueError(f"unknown score_adjust mode {mode!r}")
    hl = float((spec or {}).get("halflife", 1080.0))
    clip = (float((spec or {}).get("lo", 0.0)), float((spec or {}).get("hi", 1.0)))

    p = panel[["ticker", "score"]].copy()
    p["_t"] = np.arange(len(p))  # remember the original order
    ts = pd.DatetimeIndex(panel.index)
    p["_ts"] = ts
    if "atr_n" in panel.columns:
        p["atr_n"] = panel["atr_n"].to_numpy(np.float64)

    # work on a (ticker,time)-sorted copy so groupby/ewm are causal along time
    p = p.sort_values(["ticker", "_ts", "_t"], kind="mergesort")
    out = p["score"].to_numpy(np.float64).copy()

    def _bar_mean(x: pd.Series) -> pd.Series:
        return x.groupby(p["_ts"].to_numpy()).transform("mean")

    adj = pd.Series(out, index=p.index)
    if mode in ("tdm", "tdm_atr", "tz"):
        mu, sd = _ew_stats(p.assign(score=adj), hl)
        mu_f = mu.where(mu.notna(), p["score"])  # warm-up: no adjustment
        panel_mu = _bar_mean(mu_f)
        if mode == "tz":
            sd_f = sd.where(sd.notna() & (sd > 1e-6), np.nan)
            panel_sd = _bar_mean(sd_f.fillna(sd_f.mean() if sd_f.notna().any() else 1.0))
            z = (p["score"] - mu_f) / sd_f
            adj = (panel_mu + z.fillna(0.0) * panel_sd).astype(np.float64)
        else:
            adj = (p["score"] - mu_f + panel_mu).astype(np.float64)
    if mode == "csdm":
        # per-bar median removed; level re-based to a slow causal level (EW mean of all scores)
        bar_med = p["score"].groupby(p["_ts"].to_numpy()).transform("median")
        per_bar = bar_med.groupby(p["_ts"].to_numpy()).first().sort_index()
        lvl = per_bar.expanding(min_periods=20).mean().shift(1).bfill()  # causal level
        level = pd.Series(p["_ts"].map(lvl).to_numpy(np.float64), index=p.index).fillna(per_bar.iloc[:20].mean())
        adj = p["score"] - bar_med + level
    if mode in ("atr", "tdm_atr"):
        atr = p["atr_n"].astype(np.float64).where(lambda s: s > 0)
        atr = atr.fillna(atr.median() if atr.notna().any() else 0.01)
        ref = atr.groupby(p["_ts"].to_numpy()).transform("median")
        panel_lvl = _bar_mean(adj)
        scale = (ref / atr).clip(0.33, 3.0)
        adj = panel_lvl + (adj - panel_lvl) * scale

    adj = adj.clip(*clip)
    res = pd.Series(adj.to_numpy(np.float64), index=p["_t"].to_numpy())
    res = res.sort_index()
    return pd.Series(res.to_numpy(np.float64), index=panel.index)
