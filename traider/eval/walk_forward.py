"""Calendar walk-forward helpers (no trainer dependency)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class MonthSlice:
    """One calendar-month evaluation window."""

    tag: str
    date_from: str
    date_to: str
    is_holdout: bool
    metrics: dict[str, Any] = field(default_factory=dict)


def _month_bounds(ts: pd.Timestamp) -> tuple[str, str]:
    start = ts.replace(day=1).normalize()
    if start.month == 12:
        end = start.replace(year=start.year + 1, month=1, day=1) - pd.Timedelta(days=1)
    else:
        end = start.replace(month=start.month + 1, day=1) - pd.Timedelta(days=1)
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


def list_month_slices(
    frames: dict[str, pd.DataFrame],
    *,
    holdout_months: int = 6,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[MonthSlice]:
    """Build calendar-month slices; last ``holdout_months`` are tagged holdout."""
    idx: pd.DatetimeIndex | None = None
    for df in frames.values():
        ix = pd.DatetimeIndex(pd.to_datetime(df.index))
        idx = ix if idx is None else idx.union(ix)
    if idx is None or len(idx) == 0:
        raise ValueError("empty frames for walk-forward")
    idx = idx.sort_values()
    if date_from:
        idx = idx[idx >= pd.Timestamp(date_from)]
    if date_to:
        idx = idx[idx < pd.Timestamp(date_to) + pd.Timedelta(days=1)]
    if len(idx) == 0:
        raise ValueError("no bars in walk-forward range")

    months = sorted({(int(t.year), int(t.month)) for t in idx})
    slices: list[MonthSlice] = []
    for y, m in months:
        d0, d1 = _month_bounds(pd.Timestamp(year=y, month=m, day=1))
        slices.append(
            MonthSlice(
                tag=f"{y:04d}-{m:02d}",
                date_from=d0,
                date_to=d1,
                is_holdout=False,
            )
        )
    n_hold = max(0, min(int(holdout_months), len(slices)))
    for s in slices[-n_hold:]:
        s.is_holdout = True
    return slices


def expanding_train_val_test_cuts(
    index: pd.DatetimeIndex,
    *,
    train_months: int = 12,
    val_months: int = 2,
    test_months: int = 1,
    step_months: int = 1,
    embargo: pd.Timedelta | None = None,
) -> list[dict[str, pd.Timestamp]]:
    """Nested walk-forward cuts on a sorted DatetimeIndex.

    Each fold returns absolute timestamps:
    ``train_end`` (exclusive), ``val_end`` (exclusive), ``test_end`` (exclusive),
    with optional embargo gaps between adjacent windows.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(index)).sort_values().unique()
    if len(idx) == 0:
        return []
    start = idx[0].to_period("M").to_timestamp()
    end = idx[-1]
    embargo_td = embargo if embargo is not None else pd.Timedelta(0)
    folds: list[dict[str, pd.Timestamp]] = []
    cursor = start + pd.DateOffset(months=int(train_months))
    while True:
        train_end = pd.Timestamp(cursor)
        val_start = train_end + embargo_td
        val_end = val_start + pd.DateOffset(months=int(val_months))
        test_start = val_end + embargo_td
        test_end = test_start + pd.DateOffset(months=int(test_months))
        if test_end > end + pd.Timedelta(days=1):
            break
        # Need at least one bar in each window.
        n_train = int(((idx >= start) & (idx < train_end)).sum())
        n_val = int(((idx >= val_start) & (idx < val_end)).sum())
        n_test = int(((idx >= test_start) & (idx < test_end)).sum())
        if n_train > 0 and n_val > 0 and n_test > 0:
            folds.append(
                {
                    "train_start": pd.Timestamp(start),
                    "train_end": train_end,
                    "val_start": pd.Timestamp(val_start),
                    "val_end": pd.Timestamp(val_end),
                    "test_start": pd.Timestamp(test_start),
                    "test_end": pd.Timestamp(test_end),
                }
            )
        cursor = cursor + pd.DateOffset(months=int(step_months))
    return folds
