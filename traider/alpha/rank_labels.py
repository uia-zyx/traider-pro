"""Causal multi-ticker features and next-open ranking targets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from traider.alpha.panel_v4 import build_or_load_ticker_features
from traider.features.v4 import add_cross_sectional_ranks
from traider.logutil import get_logger

log = get_logger("traider.alpha.rank_labels")


def build_rank_panel(
    tickers: list[str],
    data_dir: Path,
    *,
    lookback_days: int,
    horizons: tuple[int, ...],
) -> pd.DataFrame:
    max_horizon = max(horizons)
    chunks: list[pd.DataFrame] = []
    failures: list[str] = []
    for t in dict.fromkeys(tickers):
        try:
            df = build_or_load_ticker_features(
                t,
                data_dir,
                lookback_days=lookback_days,
                max_lag=pd.Timedelta(days=1),
                force=False,
            )
        except Exception as e:
            log.warning("skip %s: %s", t, e)
            failures.append(f"{t}: {e}")
            continue
        if len(df) < max_horizon + 200:
            failures.append(f"{t}: only {len(df)} bars for horizon {max_horizon}")
            continue
        part = df.copy()
        part["ticker"] = t
        close = part["close"].astype(float)
        next_open = part["open"].astype(float).shift(-1)
        for h in horizons:
            part[f"fwd_ret_{h}"] = close.shift(-h) / next_open - 1.0
            part[f"fwd_end_{h}"] = part.index.to_series().shift(-h)
        chunks.append(part)
    if failures:
        raise RuntimeError("ranking universe has missing data: " + "; ".join(failures))
    if len(chunks) < 2:
        raise RuntimeError("ranking features require at least two tickers")
    panel = pd.concat(chunks, axis=0).sort_index()
    panel = add_cross_sectional_ranks(panel)
    return panel


def rank_labels(
    panel: pd.DataFrame,
    horizon: int,
    *,
    vol_scale: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    col = f"fwd_ret_{int(horizon)}"
    if col not in panel.columns:
        raise KeyError(col)
    fwd = panel[col].astype(float).replace([np.inf, -np.inf], np.nan)
    cross = fwd.groupby(level=0)
    y_ret = (fwd - cross.transform("mean")).where(cross.transform("count") >= 2)
    if vol_scale and "atr_n" in panel.columns:
        atr = panel["atr_n"].astype(float).clip(lower=1e-4)
        y_ret = y_ret / atr
    y_rank = y_ret.groupby(level=0).rank(pct=True)
    # Each cross-sectional rank depends on the latest label in the whole cross-section.
    endpoints = panel[f"fwd_end_{horizon}"].where(fwd.notna())
    label_end = pd.DatetimeIndex(endpoints.groupby(level=0).transform("max").where(y_rank.notna()))
    return y_ret.to_numpy(np.float64), y_rank.to_numpy(np.float64), label_end
