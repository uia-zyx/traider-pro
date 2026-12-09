"""Fixed trend ensemble — no per-ticker rule selection."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _ema(close: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(close).ewm(span=span, adjust=False).mean().to_numpy(dtype=np.float64)


def _donchian_pos(close: np.ndarray, lookback: int) -> np.ndarray:
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    out = np.zeros(n, dtype=np.float64)
    if n <= lookback + 1:
        return out
    for t in range(lookback, n):
        window = c[t - lookback : t]
        hi = float(window.max())
        lo = float(window.min())
        span = max(hi - lo, 1e-12)
        # Map breakout intensity to [-1, 1]
        out[t] = float(np.clip((c[t] - lo) / span * 2.0 - 1.0, -1.0, 1.0))
    return out


def ensemble_signal(close: np.ndarray) -> np.ndarray:
    """Average of EMA crosses + Donchian positions; output in [-1, 1]."""
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    if n < 10:
        return np.zeros(n, dtype=np.float64)

    parts: list[np.ndarray] = []
    for fast, slow in ((8, 32), (16, 64), (32, 128), (64, 256)):
        if n <= slow + 2:
            continue
        f = _ema(c, fast)
        s = _ema(c, slow)
        atr_proxy = pd.Series(c).diff().abs().rolling(slow, min_periods=1).mean().to_numpy()
        atr_proxy = np.clip(atr_proxy, 1e-8, None)
        parts.append(np.tanh((f - s) / atr_proxy))
    for lb in (48, 96, 192):
        if n > lb + 2:
            parts.append(_donchian_pos(c, lb))
    if not parts:
        return np.zeros(n, dtype=np.float64)
    stacked = np.stack(parts, axis=0)
    stacked = np.nan_to_num(stacked, nan=0.0, posinf=0.0, neginf=0.0)
    sig = np.mean(stacked, axis=0)
    return np.clip(sig, -1.0, 1.0).astype(np.float64)


def vol_target_weights(
    signal: np.ndarray,
    vol: np.ndarray,
    *,
    target_vol: float = 0.01,
    gross: float = 1.0,
    eps: float = 1e-8,
) -> np.ndarray:
    """Size each name as sign(signal) * (target_vol / vol), then scale to gross."""
    sig = np.asarray(signal, dtype=np.float64).reshape(-1)
    v = np.asarray(vol, dtype=np.float64).reshape(-1)
    if sig.shape != v.shape:
        raise ValueError("signal/vol shape mismatch")
    raw = np.sign(sig) * np.abs(sig) * (float(target_vol) / np.clip(v, eps, None))
    g = float(np.nansum(np.abs(raw)))
    if g < eps:
        return np.zeros_like(raw)
    return (raw * (float(gross) / g)).astype(np.float64)
