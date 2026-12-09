"""Lightweight Hierarchical Risk Parity (Lopez de Prado) — numpy-only."""
from __future__ import annotations

import numpy as np


def _corr_distance(corr: np.ndarray) -> np.ndarray:
    c = np.clip(corr, -1.0, 1.0)
    d = np.sqrt(np.clip(0.5 * (1.0 - c), 0.0, None))
    np.fill_diagonal(d, 0.0)
    return d


def _simple_linkage(dist: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Single-linkage clustering; returns linkage rows and leaf order."""
    n = dist.shape[0]
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    active = list(range(n))
    dmat = dist.copy().astype(np.float64)
    np.fill_diagonal(dmat, np.inf)
    link: list[list[float]] = []
    next_id = n
    while len(active) > 1:
        best_v = np.inf
        best: tuple[int, int] | None = None
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                a, b = active[i], active[j]
                v = float(np.min(dmat[np.ix_(members[a], members[b])]))
                if v < best_v:
                    best_v = v
                    best = (a, b)
        assert best is not None
        a, b = best
        link.append([float(a), float(b), best_v, float(len(members[a]) + len(members[b]))])
        members[next_id] = members[a] + members[b]
        active = [x for x in active if x not in (a, b)] + [next_id]
        next_id += 1
    order = members[next_id - 1]
    return np.asarray(link, dtype=np.float64), order


def _cluster_var(cov: np.ndarray, items: list[int]) -> float:
    sub = cov[np.ix_(items, items)]
    inv = 1.0 / np.clip(np.diag(sub), 1e-12, None)
    w = inv / inv.sum()
    return float(w @ sub @ w)


def hrp_weights(cov: np.ndarray, *, gross: float = 1.0) -> np.ndarray:
    """Long-only HRP weights summing to ``gross``."""
    cov = np.asarray(cov, dtype=np.float64)
    n = cov.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.array([gross], dtype=np.float64)

    std = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    corr = cov / np.outer(std, std)
    dist = _corr_distance(corr)
    _link, order = _simple_linkage(dist)

    weights: dict[tuple[int, ...], float] = {tuple(order): 1.0}
    clusters: list[list[int]] = [order]
    while clusters:
        cl = clusters.pop(0)
        if len(cl) <= 1:
            continue
        split = max(1, len(cl) // 2)
        left, right = cl[:split], cl[split:]
        if not right:
            continue
        v_l = _cluster_var(cov, left)
        v_r = _cluster_var(cov, right)
        a_l = 1.0 - v_l / (v_l + v_r + 1e-12)
        parent_w = weights.pop(tuple(cl))
        weights[tuple(left)] = parent_w * a_l
        weights[tuple(right)] = parent_w * (1.0 - a_l)
        clusters.extend([left, right])

    out = np.zeros(n, dtype=np.float64)
    for items, ww in weights.items():
        idxs = list(items)
        if len(idxs) == 1:
            out[idxs[0]] = ww
            continue
        var = np.clip(np.diag(cov)[idxs], 1e-12, None)
        inv = 1.0 / var
        inv /= inv.sum()
        for i, ix in enumerate(idxs):
            out[ix] = ww * inv[i]
    s = float(out.sum())
    if s > 1e-12:
        out *= gross / s
    return out


def hrp_long_short_from_scores(
    scores: np.ndarray,
    cov: np.ndarray,
    *,
    gross: float = 1.0,
    k_long: int = 3,
    k_short: int = 3,
) -> np.ndarray:
    """HRP on long and short sleeves separately, then combine."""
    s = np.asarray(scores, dtype=np.float64)
    n = s.size
    order = np.argsort(s)
    shorts = list(order[: max(0, min(k_short, n))])
    longs = list(order[::-1][: max(0, min(k_long, n))])
    w = np.zeros(n, dtype=np.float64)
    if longs:
        wl = hrp_weights(cov[np.ix_(longs, longs)], gross=gross / 2 if shorts else gross)
        for i, ix in enumerate(longs):
            w[ix] = wl[i]
    if shorts:
        ws = hrp_weights(cov[np.ix_(shorts, shorts)], gross=gross / 2 if longs else gross)
        for i, ix in enumerate(shorts):
            w[ix] = -ws[i]
    return w
