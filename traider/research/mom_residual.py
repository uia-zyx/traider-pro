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
    returns = pd.DataFrame({
        ticker: pd.Series(closes[ticker], dtype=float).pct_change(win, fill_method=None)
        for ticker in tickers
    })
    residual = returns.sub(returns.mean(axis=1), axis=0)
    ranks = residual.rank(axis=1, method="average")
    denominators = (residual.notna().sum(axis=1) - 1).replace(0, np.nan)
    scores = (0.05 + 0.90 * ranks.sub(1.0).div(denominators, axis=0)).fillna(0.5)
    return {ticker: scores[ticker].to_numpy(dtype=np.float64) for ticker in tickers}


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
        t: frames[t].reindex(idx)["close"].ffill().to_numpy(np.float64) for t in tickers
    }
    aligned = mom_residual_scores(closes, win=win)
    # Re-expand to each ticker's native index (ffill) so callers keep per-frame lengths.
    out: dict[str, np.ndarray] = {}
    for t in tickers:
        ser = pd.Series(aligned[t], index=idx)
        out[t] = (
            ser.reindex(pd.DatetimeIndex(pd.to_datetime(frames[t].index)))
            .ffill()
            .fillna(0.5)
            .to_numpy(np.float64)
        )
    return out
