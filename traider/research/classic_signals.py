"""Classic rule-based signals for frontier baselines."""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma_cross_side(close: np.ndarray, *, fast: int = 10, slow: int = 40) -> np.ndarray:
    """+1 long / -1 short / 0 flat from SMA crossover (causal)."""
    c = pd.Series(np.asarray(close, dtype=np.float64))
    f = c.rolling(fast, min_periods=fast).mean()
    s = c.rolling(slow, min_periods=slow).mean()
    side = np.where(f > s, 1.0, np.where(f < s, -1.0, 0.0))
    side[:slow] = 0.0
    return side.astype(np.float64)


def donchian_side(high: np.ndarray, low: np.ndarray, close: np.ndarray, *, win: int = 20) -> np.ndarray:
    """Breakout: long on close > prior Donchian high, short on close < prior low."""
    h = pd.Series(np.asarray(high, dtype=np.float64))
    l = pd.Series(np.asarray(low, dtype=np.float64))
    c = np.asarray(close, dtype=np.float64)
    up = h.rolling(win, min_periods=win).max().shift(1)
    dn = l.rolling(win, min_periods=win).min().shift(1)
    side = np.zeros(len(c), dtype=np.float64)
    side = np.where(c > up.to_numpy(), 1.0, side)
    side = np.where(c < dn.to_numpy(), -1.0, side)
    return side


def rsi_mean_rev_side(close: np.ndarray, *, period: int = 14, lo: float = 30, hi: float = 70) -> np.ndarray:
    """Mean-reversion: long when RSI < lo, short when RSI > hi."""
    c = pd.Series(np.asarray(close, dtype=np.float64))
    d = c.diff()
    gain = d.clip(lower=0).rolling(period, min_periods=period).mean()
    loss = (-d.clip(upper=0)).rolling(period, min_periods=period).mean()
    # Zero loss with positive gains implies RSI 100. A flat window is neutral.
    rs = (gain / loss).mask((gain == 0) & (loss == 0), 1.0)
    rsi = 100 - (100 / (1 + rs))
    r = rsi.to_numpy(dtype=np.float64)
    side = np.zeros(len(c), dtype=np.float64)
    side = np.where(r < lo, 1.0, side)
    side = np.where(r > hi, -1.0, side)
    return side


def score_from_side(side: np.ndarray) -> np.ndarray:
    """Map side ∈ {-1,0,1} to pseudo-probability score in (0,1) for portfolio engines."""
    s = np.asarray(side, dtype=np.float64)
    return (0.5 + 0.35 * s).astype(np.float64)
