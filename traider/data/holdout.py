"""Calendar holdout helpers — last N months frozen out of train/tune."""
from __future__ import annotations

import pandas as pd


def holdout_cut_ts(index: pd.DatetimeIndex, holdout_months: int) -> pd.Timestamp | None:
    """First timestamp of the frozen holdout window, or None if disabled/too short."""
    if holdout_months <= 0 or len(index) == 0:
        return None
    end = pd.Timestamp(index.max())
    # Approximate: N calendar months back from last bar
    cut = (end - pd.DateOffset(months=int(holdout_months))).normalize()
    if cut <= pd.Timestamp(index.min()):
        return None
    return cut


def apply_holdout_to_full(
    full: pd.DataFrame, holdout_months: int
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Split full frame into trainable prefix and frozen holdout suffix."""
    if full.empty or holdout_months <= 0:
        return full, None
    idx = pd.DatetimeIndex(pd.to_datetime(full.index))
    cut = holdout_cut_ts(idx, holdout_months)
    if cut is None:
        return full, None
    trainable = full.loc[idx < cut].copy()
    holdout = full.loc[idx >= cut].copy()
    if trainable.empty:
        return full, None
    return trainable, holdout if not holdout.empty else None
