"""Direct policy optimization via differentiable portfolio returns (numpy)."""
from __future__ import annotations

from typing import Any

import numpy as np


class DirectPolicyNet:
    """Linear map features → score, then tanh → weight; shared across names."""

    def __init__(self, n_features: int, hidden: int = 16, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n_features = int(n_features)
        self.hidden = int(hidden)
        scale1 = 1.0 / max(1, n_features) ** 0.5
        scale2 = 1.0 / max(1, hidden) ** 0.5
        self.W1 = rng.normal(0, scale1, size=(n_features, hidden))
        self.b1 = np.zeros(hidden, dtype=np.float64)
        self.W2 = rng.normal(0, scale2, size=(hidden, 1))
        self.b2 = np.zeros(1, dtype=np.float64)

    def forward(self, feats: np.ndarray) -> np.ndarray:
        """feats: (T, N, D) → weights (T, N) with sum(|w|)=1 per bar when possible."""
        x = np.asarray(feats, dtype=np.float64)
        t, n, d = x.shape
        flat = x.reshape(t * n, d)
        h = np.tanh(flat @ self.W1 + self.b1)
        score = (h @ self.W2 + self.b2).reshape(t, n)
        w = np.tanh(score)
        # Normalize gross exposure per bar
        g = np.sum(np.abs(w), axis=1, keepdims=True)
        g = np.clip(g, 1e-8, None)
        return w / g

    def batch_sharpe(
        self, feats: np.ndarray, rets: np.ndarray, *, cost: float = 1e-4
    ) -> float:
        w = self.forward(feats)
        pnl = np.sum(w * rets, axis=1)
        dw = np.diff(w, axis=0, prepend=w[:1] * 0)
        pnl = pnl - cost * np.sum(np.abs(dw), axis=1)
        sd = float(np.std(pnl))
        if sd < 1e-12:
            return 0.0
        return float(np.mean(pnl) / sd * np.sqrt(252.0))


def train_direct_policy(
    net: DirectPolicyNet,
    feats: np.ndarray,
    rets: np.ndarray,
    *,
    steps: int = 50,
    lr: float = 0.05,
    cost: float = 1e-4,
    seed: int = 0,
) -> dict[str, Any]:
    """Finite-difference ascent on Sharpe (stable, no autograd dependency)."""
    rng = np.random.default_rng(seed)
    best = net.batch_sharpe(feats, rets, cost=cost)
    params = [net.W1, net.b1, net.W2, net.b2]
    for _ in range(int(steps)):
        for p in params:
            noise = rng.normal(0, 0.02, size=p.shape)
            p += lr * noise
            cur = net.batch_sharpe(feats, rets, cost=cost)
            if cur >= best:
                best = cur
            else:
                p -= lr * noise  # revert
        lr *= 0.98
    return {"sharpe": float(best), "steps": int(steps)}
