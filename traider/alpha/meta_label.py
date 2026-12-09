"""Meta-labeling: primary signal gives side; secondary model sizes the trade."""
from __future__ import annotations

from typing import Any

import numpy as np


class MetaLabelModel:
    def __init__(self, backend: str, model: Any):
        self.backend = backend
        self.model = model

    @staticmethod
    def _design(X: np.ndarray, side: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        side = np.asarray(side, dtype=np.float64).reshape(-1)
        if side.shape[0] != X.shape[0]:
            raise ValueError("side length mismatch")
        return np.concatenate([X, side.reshape(-1, 1)], axis=1)

    def predict_proba(self, X: np.ndarray, side: np.ndarray | None = None) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if side is None:
            # Treat last column as already including side, or zeros.
            Xs = X
        else:
            Xs = self._design(X, side)
        if self.backend == "sklearn":
            p1 = np.asarray(self.model.predict_proba(Xs)[:, 1], dtype=np.float64)
        else:
            p1 = np.asarray(self.model.predict(Xs), dtype=np.float64)
        p1 = np.clip(p1, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p1, p1])


def fit_meta_labeler(
    X: np.ndarray,
    y: np.ndarray,
    side: np.ndarray,
    *,
    min_samples: int = 200,
) -> MetaLabelModel:
    """Fit P(primary trade succeeds) using features + signed side."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    side = np.asarray(side, dtype=np.float64).reshape(-1)
    if X.shape[0] != y.shape[0] or y.shape[0] != side.shape[0]:
        raise ValueError("X/y/side length mismatch")
    if X.shape[0] < min_samples or len(np.unique(y)) < 2:
        raise ValueError("not enough labeled samples for meta-labeler")

    Xs = MetaLabelModel._design(X, side)
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier

        clf = HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.06,
            max_iter=120,
            min_samples_leaf=40,
            random_state=42,
        )
        clf.fit(Xs, y)
        return MetaLabelModel("sklearn", clf)
    except Exception:
        w = np.zeros(Xs.shape[1], dtype=np.float64)
        b = 0.0
        for _ in range(200):
            z = Xs @ w + b
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
            g = p - y.astype(np.float64)
            w -= 0.05 * (Xs.T @ g) / len(y)
            b -= 0.05 * float(g.mean())

        class _Logit:
            def __init__(self, ww, bb):
                self.w, self.b = ww, bb

            def predict(self, Xn):
                z = Xn @ self.w + self.b
                return 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))

        return MetaLabelModel("numpy", _Logit(w, b))


def meta_size_multiplier(
    proba_success: np.ndarray,
    *,
    enter_th: float = 0.55,
) -> np.ndarray:
    """Map success probability to [0, 1] size multiplier with entry threshold."""
    p = np.asarray(proba_success, dtype=np.float64).reshape(-1)
    out = np.zeros_like(p)
    mask = p >= float(enter_th)
    out[mask] = (p[mask] - float(enter_th)) / max(1e-8, 1.0 - float(enter_th))
    return np.clip(out, 0.0, 1.0)
