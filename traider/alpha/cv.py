"""Purged k-fold with embargo for overlapping financial labels."""
from __future__ import annotations

import numpy as np
import pandas as pd


def forward_label_folds(
    times: pd.DatetimeIndex,
    label_end: pd.DatetimeIndex,
    *,
    n_splits: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding training folds anchored on when each label became observable."""
    unique = times.unique().sort_values()
    if len(times) != len(label_end) or n_splits < 2 or len(unique) < 20 * (n_splits + 1):
        raise ValueError(f"not enough unique timestamps for {n_splits} forward folds")
    blocks = np.array_split(np.arange(len(unique)), n_splits + 1)
    folds = []
    for i, block in enumerate(blocks[1:], 1):
        start = unique[block[0]]
        train = np.flatnonzero((times < start) & (label_end < start))
        val_mask = times >= start
        if i < n_splits:
            end = unique[blocks[i + 1][0]]
            val_mask &= (times < end) & (label_end < end)
        val = np.flatnonzero(val_mask)
        if len(train) >= 100 and len(val) >= 50:
            folds.append((train, val))
    if len(folds) < 2:
        raise ValueError("forward CV produced fewer than two usable folds")
    return folds


def holdout_label_split(
    times: pd.DatetimeIndex, label_end: pd.DatetimeIndex, cut: pd.Timestamp | None
) -> tuple[np.ndarray, np.ndarray]:
    """Pre-cut starts with post-cut label ends belong to neither partition."""
    valid = ~label_end.isna()
    if cut is None:
        return valid, np.zeros(len(times), dtype=bool)
    return valid & (times < cut) & (label_end < cut), valid & (times >= cut)


def validation_metadata(
    times: pd.DatetimeIndex, label_end: pd.DatetimeIndex, cut: pd.Timestamp | None
) -> dict[str, str | int | None]:
    return {
        "validation_protocol": "expanding_label_end_v1",
        "holdout_cut": cut.isoformat() if cut is not None else None,
        "train_label_end": label_end.max().isoformat(),
        "n_train": len(times),
    }


def purged_kfold_indices(
    n: int,
    *,
    n_splits: int = 5,
    embargo: int = 54,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Time-ordered folds on row indices; purge + embargo counted in rows.

    Prefer :func:`purged_kfold_time_indices` for multi-ticker panels where many
    rows share one timestamp — row embargo understates the true time gap.
    """
    if n_splits < 2 or n < n_splits * 100:
        raise ValueError(f"not enough rows for purged CV: n={n}, splits={n_splits}")
    fold_sizes = np.full(n_splits, n // n_splits, dtype=int)
    fold_sizes[: n % n_splits] += 1
    boundaries = np.cumsum(fold_sizes)
    starts = np.concatenate([[0], boundaries[:-1]])
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for s, e in zip(starts, boundaries):
        val = np.arange(s, e)
        emb_end = min(n, e + int(embargo))
        train_mask = np.ones(n, dtype=bool)
        train_mask[s:emb_end] = False
        purge_start = max(0, s - int(embargo))
        train_mask[purge_start:s] = False
        train = np.where(train_mask)[0]
        if len(train) < 100 or len(val) < 50:
            continue
        folds.append((train, val))
    if len(folds) < 2:
        raise ValueError("purged CV produced <2 usable folds")
    return folds


def purged_kfold_time_indices(
    times: np.ndarray | pd.DatetimeIndex,
    *,
    n_splits: int = 5,
    embargo_bars: int = 54,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Purged k-fold where folds and embargo are measured in unique timestamps.

    ``times`` is aligned with panel rows (many rows may share one timestamp).
    Embargo of ``embargo_bars`` drops every row whose timestamp ordinal falls
    within that many unique bars of the validation window.
    """
    ts = pd.DatetimeIndex(pd.to_datetime(np.asarray(times)))
    if len(ts) == 0:
        raise ValueError("empty times for purged CV")
    uniq = ts.unique().sort_values()
    n_u = len(uniq)
    if n_splits < 2 or n_u < n_splits * 20:
        raise ValueError(
            f"not enough unique timestamps for purged CV: n_times={n_u}, splits={n_splits}"
        )
    ord_map = {t: i for i, t in enumerate(uniq)}
    ords = np.asarray([ord_map[t] for t in ts], dtype=np.int64)

    fold_sizes = np.full(n_splits, n_u // n_splits, dtype=int)
    fold_sizes[: n_u % n_splits] += 1
    boundaries = np.cumsum(fold_sizes)
    starts = np.concatenate([[0], boundaries[:-1]])
    emb = int(max(0, embargo_bars))
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for s, e in zip(starts, boundaries):
        val_mask = (ords >= s) & (ords < e)
        val = np.where(val_mask)[0]
        ban_lo = max(0, s - emb)
        ban_hi = min(n_u - 1, e - 1 + emb)
        banned = (ords >= ban_lo) & (ords <= ban_hi)
        train = np.where(~banned)[0]
        if len(train) < 100 or len(val) < 50:
            continue
        folds.append((train, val))
    if len(folds) < 2:
        raise ValueError("purged time CV produced <2 usable folds")
    return folds
