"""Cross-sectional residual momentum scores (overnight squeeze champion signal)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def mom_residual_scores(
    closes: dict[str, np.ndarray],
    *,
    win: int = 60,
) -> dict[str, np.ndarray]:
    """Demeaned rolling momentum → rank score in (0.05, 0.95)."""
    tickers = list(closes.keys())
    if not tickers:
        return {}
    rets = []
    for t in tickers:
        c = np.asarray(closes[t], dtype=np.float64)
        r = pd.Series(c).pct_change(win).fillna(0.0).to_numpy(dtype=np.float64)
        rets.append(r)
    mat = np.column_stack(rets)
    mu = np.nanmean(mat, axis=1, keepdims=True)
    z = mat - mu
    n = z.shape[1]
    ranks = np.empty_like(z)
    order = np.argsort(z, axis=1)
    for i in range(z.shape[0]):
        ranks[i, order[i]] = np.linspace(0.05, 0.95, n)
    return {t: ranks[:, j].astype(np.float64) for j, t in enumerate(tickers)}


def mom_residual_from_frames(
    frames: dict[str, pd.DataFrame],
    tickers: list[str],
    *,
    win: int = 60,
) -> dict[str, np.ndarray]:
    # Align to common calendar — panel frames can differ by ±1 bar per ticker.
    idx = None
    for t in tickers:
        ix = pd.DatetimeIndex(pd.to_datetime(frames[t].index))
        idx = ix if idx is None else idx.intersection(ix)
    if idx is None or len(idx) == 0:
        return {t: np.full(len(frames[t]), 0.5, dtype=np.float64) for t in tickers}
    idx = idx.sort_values()
    closes = {
        t: frames[t].reindex(idx)["close"].ffill().bfill().to_numpy(np.float64) for t in tickers
    }
    aligned = mom_residual_scores(closes, win=win)
    # Re-expand to each ticker's native index (ffill) so callers keep per-frame lengths.
    out: dict[str, np.ndarray] = {}
    for t in tickers:
        ser = pd.Series(aligned[t], index=idx)
        out[t] = (
            ser.reindex(pd.DatetimeIndex(pd.to_datetime(frames[t].index)))
            .ffill()
            .bfill()
            .fillna(0.5)
            .to_numpy(np.float64)
        )
    return out
