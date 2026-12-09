"""Time-align multi-ticker OHLCV+feature frames (no row-tail iloc join)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _as_datetime_index(idx: Any, n: int) -> pd.DatetimeIndex:
    if isinstance(idx, pd.DatetimeIndex):
        return idx
    try:
        return pd.DatetimeIndex(pd.to_datetime(idx))
    except Exception:
        # Synthetic evenly spaced index if caller passed RangeIndex
        return pd.date_range("2000-01-01", periods=n, freq="10min")


def align_ticker_frames(
    dfs: dict[str, pd.DataFrame],
    tickers: list[str],
    *,
    how: str = "outer",
    ffill_limit: int | None = None,
) -> tuple[pd.DatetimeIndex, dict[str, pd.DataFrame], np.ndarray]:
    """Align tickers on a shared DatetimeIndex.

    - ``outer`` (default): union of timestamps in the overlapping calendar
      window [max(starts), min(ends)], forward-fill gaps, missing mask True
      where the original bar was absent.
    - ``inner``: intersection of timestamps only (no ffill).

    Returns
    -------
    index : DatetimeIndex length T
    aligned : dict ticker → DataFrame length T (same columns as input)
    missing : bool array shape (T, n) — True where bar was missing before ffill
    """
    if not tickers:
        raise ValueError("need >= 1 ticker")
    if how not in ("outer", "inner"):
        raise ValueError(f"how must be outer|inner, got {how!r}")

    frames: dict[str, pd.DataFrame] = {}
    for t in tickers:
        if t not in dfs:
            raise KeyError(f"missing ticker frame: {t}")
        raw = dfs[t]
        if raw.empty:
            raise ValueError(f"{t}: empty frame")
        idx = _as_datetime_index(raw.index, len(raw))
        d = raw.copy()
        d.index = idx
        d = d[~d.index.duplicated(keep="last")].sort_index()
        frames[t] = d

    starts = [frames[t].index.min() for t in tickers]
    ends = [frames[t].index.max() for t in tickers]
    win_start = max(starts)
    win_end = min(ends)
    if win_start > win_end:
        raise ValueError(
            f"no overlapping calendar window across tickers "
            f"(start={win_start}, end={win_end})"
        )

    clipped = {t: frames[t].loc[win_start:win_end] for t in tickers}
    if how == "inner":
        idx = clipped[tickers[0]].index
        for t in tickers[1:]:
            idx = idx.intersection(clipped[t].index)
        idx = idx.sort_values()
        if len(idx) == 0:
            raise ValueError("inner join produced empty index")
        aligned = {t: clipped[t].reindex(idx) for t in tickers}
        missing = np.zeros((len(idx), len(tickers)), dtype=bool)
        return idx, aligned, missing

    # outer: union of timestamps in the overlap window
    idx = clipped[tickers[0]].index
    for t in tickers[1:]:
        idx = idx.union(clipped[t].index)
    idx = idx.sort_values()
    if len(idx) == 0:
        raise ValueError("outer join produced empty index")

    missing = np.zeros((len(idx), len(tickers)), dtype=bool)
    aligned: dict[str, pd.DataFrame] = {}
    for j, t in enumerate(tickers):
        present = clipped[t].index
        miss = ~idx.isin(present)
        missing[:, j] = miss.to_numpy() if hasattr(miss, "to_numpy") else np.asarray(miss)
        re = clipped[t].reindex(idx)
        # Forward-fill within session gaps; then back-fill leading gaps once
        # so we never leave NaN that would crash the env.
        re = re.ffill(limit=ffill_limit).bfill(limit=ffill_limit)
        if re.isna().any().any():
            re = re.ffill().bfill()
        aligned[t] = re

    return idx, aligned, missing


def index_to_unix_seconds(idx: pd.DatetimeIndex) -> np.ndarray:
    """Unix seconds for LWC / day_id. Handles ns|us|ms units."""
    try:
        arr = np.asarray(pd.to_datetime(idx).to_numpy(), dtype="datetime64[s]")
        return arr.astype(np.int64)
    except Exception:
        return np.arange(len(idx), dtype=np.int64)
