"""Fast triple-barrier labels (numba if available, else numpy)."""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from numba import njit

    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False

    def njit(*_a, **_k):  # type: ignore
        def deco(fn):
            return fn

        return deco


@njit(cache=True)
def _tb_core(
    px: np.ndarray,
    pt_abs: np.ndarray,
    sl_abs: np.ndarray,
    max_horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = px.shape[0]
    y = np.zeros(n, dtype=np.int8)
    ret = np.full(n, np.nan)
    held = np.zeros(n, dtype=np.int16)
    for t in range(n - 1):
        entry = px[t]
        if entry <= 0.0:
            continue
        up = entry + pt_abs[t]
        dn = entry - sl_abs[t]
        end = min(n, t + 1 + max_horizon)
        hit = 0
        exit_i = end - 1
        for j in range(t + 1, end):
            if px[j] >= up:
                hit = 1
                exit_i = j
                break
            if px[j] <= dn:
                hit = -1
                exit_i = j
                break
        y[t] = hit
        ret[t] = px[exit_i] / entry - 1.0
        held[t] = exit_i - t
    return y, ret, held


def triple_barrier_labels(
    close: np.ndarray | pd.Series,
    *,
    pt: float = 0.05,
    sl: float = 0.025,
    max_horizon: int = 54,
) -> pd.DataFrame:
    px = np.asarray(close, dtype=np.float64)
    n = len(px)
    pt_abs = np.full(n, pt, dtype=np.float64) * px
    sl_abs = np.full(n, sl, dtype=np.float64) * px
    y, ret, held = _tb_core(px, pt_abs, sl_abs, int(max_horizon))
    return pd.DataFrame({"label": y, "ret_at_exit": ret, "bars_held": held})


def atr_barrier_labels(
    close: np.ndarray | pd.Series,
    atr: np.ndarray | pd.Series,
    *,
    pt_atr: float = 2.0,
    sl_atr: float = 1.0,
    max_horizon: int = 54,
) -> pd.DataFrame:
    px = np.asarray(close, dtype=np.float64)
    a = np.asarray(atr, dtype=np.float64)
    a = np.where(np.isfinite(a) & (a > 0), a, px * 0.01)
    pt_abs = pt_atr * a
    sl_abs = sl_atr * a
    y, ret, held = _tb_core(px, pt_abs, sl_abs, int(max_horizon))
    return pd.DataFrame({"label": y, "ret_at_exit": ret, "bars_held": held})


def uniqueness_weights(bars_held: np.ndarray, n: int) -> np.ndarray:
    """Average uniqueness: 1 / concurrency of overlapping label spans."""
    conc = np.zeros(n, dtype=np.float64)
    held = np.asarray(bars_held, dtype=np.int64)
    for t in range(n):
        h = int(held[t])
        if h <= 0:
            continue
        end = min(n, t + h + 1)
        conc[t:end] += 1.0
    w = np.ones(n, dtype=np.float64)
    for t in range(n):
        h = int(held[t])
        if h <= 0:
            w[t] = 0.0
            continue
        end = min(n, t + h + 1)
        seg = conc[t:end]
        w[t] = float(np.mean(1.0 / np.maximum(seg, 1.0)))
    return w
