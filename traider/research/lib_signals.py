"""Library-style alpha signals for overnight research (sklearn / classic TA).

Each builder returns per-ticker score arrays in ~(0,1) aligned to each frame's index.
Cross-sectional builders take the full frames dict.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from traider.research.classic_signals import score_from_side


def _close(df: pd.DataFrame) -> np.ndarray:
    return df["close"].to_numpy(np.float64)


def _hlc(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = _close(df)
    h = df["high"].to_numpy(np.float64) if "high" in df.columns else c
    l = df["low"].to_numpy(np.float64) if "low" in df.columns else c
    return h, l, c


def _rank_cs(mat: np.ndarray) -> np.ndarray:
    """Row-wise rank to (0.05, 0.95)."""
    n = mat.shape[1]
    ranks = np.empty_like(mat, dtype=np.float64)
    order = np.argsort(mat, axis=1)
    for i in range(mat.shape[0]):
        ranks[i, order[i]] = np.linspace(0.05, 0.95, n)
    return ranks


def _align_closes(frames: dict[str, pd.DataFrame], tickers: list[str]) -> tuple[pd.DatetimeIndex, np.ndarray]:
    idx = None
    for t in tickers:
        ix = pd.DatetimeIndex(pd.to_datetime(frames[t].index))
        idx = ix if idx is None else idx.intersection(ix)
    idx = idx.sort_values()
    mat = np.column_stack(
        [frames[t].reindex(idx)["close"].ffill().bfill().to_numpy(np.float64) for t in tickers]
    )
    return idx, mat


def _expand(scores_aligned: dict[str, np.ndarray], idx: pd.DatetimeIndex, frames: dict[str, pd.DataFrame], tickers: list[str]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for t in tickers:
        ser = pd.Series(scores_aligned[t], index=idx)
        out[t] = (
            ser.reindex(pd.DatetimeIndex(pd.to_datetime(frames[t].index)))
            .ffill()
            .bfill()
            .fillna(0.5)
            .to_numpy(np.float64)
        )
    return out


def signal_macd(frames: dict[str, pd.DataFrame], tickers: list[str], *, fast: int = 12, slow: int = 26, signal: int = 9) -> dict[str, np.ndarray]:
    out = {}
    for t in tickers:
        c = pd.Series(_close(frames[t]))
        ema_f = c.ewm(span=fast, adjust=False).mean()
        ema_s = c.ewm(span=slow, adjust=False).mean()
        macd = ema_f - ema_s
        sig = macd.ewm(span=signal, adjust=False).mean()
        hist = (macd - sig).to_numpy(np.float64)
        side = np.sign(hist)
        out[t] = score_from_side(side)
    return out


def signal_bbands(frames: dict[str, pd.DataFrame], tickers: list[str], *, win: int = 20, k: float = 2.0, mode: str = "revert") -> dict[str, np.ndarray]:
    out = {}
    for t in tickers:
        c = pd.Series(_close(frames[t]))
        mu = c.rolling(win, min_periods=win).mean()
        sd = c.rolling(win, min_periods=win).std()
        z = ((c - mu) / sd.replace(0, np.nan)).fillna(0.0).to_numpy(np.float64)
        if mode == "breakout":
            side = np.where(z > k, 1.0, np.where(z < -k, -1.0, 0.0))
        else:
            side = np.where(z < -k, 1.0, np.where(z > k, -1.0, 0.0))
        out[t] = score_from_side(side)
    return out


def signal_atr_breakout(frames: dict[str, pd.DataFrame], tickers: list[str], *, win: int = 20, mult: float = 1.5) -> dict[str, np.ndarray]:
    out = {}
    for t in tickers:
        h, l, c = _hlc(frames[t])
        prev_c = np.roll(c, 1)
        prev_c[0] = c[0]
        tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
        atr = pd.Series(tr).rolling(win, min_periods=win).mean().to_numpy(np.float64)
        sma = pd.Series(c).rolling(win, min_periods=win).mean().to_numpy(np.float64)
        side = np.where(c > sma + mult * atr, 1.0, np.where(c < sma - mult * atr, -1.0, 0.0))
        out[t] = score_from_side(side)
    return out


def signal_ou_zscore(frames: dict[str, pd.DataFrame], tickers: list[str], *, win: int = 40, entry: float = 1.0) -> dict[str, np.ndarray]:
    """Mean-reversion vs rolling mean (OU-style z-score)."""
    out = {}
    for t in tickers:
        c = pd.Series(_close(frames[t]))
        mu = c.rolling(win, min_periods=win).mean()
        sd = c.rolling(win, min_periods=win).std()
        z = ((c - mu) / sd.replace(0, np.nan)).fillna(0.0).to_numpy(np.float64)
        side = np.where(z < -entry, 1.0, np.where(z > entry, -1.0, 0.0))
        out[t] = score_from_side(side)
    return out


def signal_ewma_trend(frames: dict[str, pd.DataFrame], tickers: list[str], *, fast: int = 10, slow: int = 40) -> dict[str, np.ndarray]:
    out = {}
    for t in tickers:
        c = pd.Series(_close(frames[t]))
        f = c.ewm(span=fast, adjust=False).mean()
        s = c.ewm(span=slow, adjust=False).mean()
        side = np.where(f > s, 1.0, -1.0)
        out[t] = score_from_side(side)
    return out


def signal_ts_mom(frames: dict[str, pd.DataFrame], tickers: list[str], *, win: int = 60) -> dict[str, np.ndarray]:
    out = {}
    for t in tickers:
        c = pd.Series(_close(frames[t]))
        r = c.pct_change(win).fillna(0.0).to_numpy(np.float64)
        out[t] = score_from_side(np.sign(r))
    return out


def signal_vol_adj_mom(frames: dict[str, pd.DataFrame], tickers: list[str], *, win: int = 60, vol_win: int = 20) -> dict[str, np.ndarray]:
    idx, mat = _align_closes(frames, tickers)
    closes = pd.DataFrame(mat, index=idx, columns=tickers)
    mom = closes.pct_change(win)
    vol = closes.pct_change().rolling(vol_win, min_periods=vol_win).std().replace(0, np.nan)
    score = (mom / vol).fillna(0.0).to_numpy(np.float64)
    ranks = _rank_cs(score)
    aligned = {t: ranks[:, j] for j, t in enumerate(tickers)}
    return _expand(aligned, idx, frames, tickers)


def signal_cs_rev(frames: dict[str, pd.DataFrame], tickers: list[str], *, win: int = 5) -> dict[str, np.ndarray]:
    """Short-horizon cross-sectional reversal."""
    idx, mat = _align_closes(frames, tickers)
    closes = pd.DataFrame(mat, index=idx, columns=tickers)
    ret = closes.pct_change(win).fillna(0.0).to_numpy(np.float64)
    ranks = _rank_cs(-ret)  # losers → high score
    aligned = {t: ranks[:, j] for j, t in enumerate(tickers)}
    return _expand(aligned, idx, frames, tickers)


def signal_low_vol(frames: dict[str, pd.DataFrame], tickers: list[str], *, win: int = 20) -> dict[str, np.ndarray]:
    idx, mat = _align_closes(frames, tickers)
    closes = pd.DataFrame(mat, index=idx, columns=tickers)
    vol = closes.pct_change().rolling(win, min_periods=win).std().fillna(0.0).to_numpy(np.float64)
    ranks = _rank_cs(-vol)  # low vol → high score
    aligned = {t: ranks[:, j] for j, t in enumerate(tickers)}
    return _expand(aligned, idx, frames, tickers)


def signal_pca_resid(frames: dict[str, pd.DataFrame], tickers: list[str], *, win: int = 60, n_comp: int = 1) -> dict[str, np.ndarray]:
    """Idiosyncratic residual momentum via sklearn PCA on returns."""
    idx, mat = _align_closes(frames, tickers)
    rets = pd.DataFrame(mat, index=idx, columns=tickers).pct_change().fillna(0.0).to_numpy(np.float64)
    n_comp = max(1, min(n_comp, len(tickers) - 1))
    resid = np.zeros_like(rets)
    # rolling expanding PCA every ~win bars for speed
    step = max(10, win // 3)
    for i in range(win, len(rets)):
        if i % step != 0 and i != len(rets) - 1:
            resid[i] = resid[i - 1]
            continue
        window = rets[i - win : i]
        try:
            pca = PCA(n_components=n_comp)
            pca.fit(window)
            recon = pca.inverse_transform(pca.transform(window[-1:]))[0]
            resid[i] = window[-1] - recon
        except Exception:
            resid[i] = 0.0
    # residual momentum = rolling sum of resid
    rsm = pd.DataFrame(resid, index=idx).rolling(win // 2, min_periods=5).sum().fillna(0.0).to_numpy(np.float64)
    ranks = _rank_cs(rsm)
    aligned = {t: ranks[:, j] for j, t in enumerate(tickers)}
    return _expand(aligned, idx, frames, tickers)


def signal_ridge_forecast(
    frames: dict[str, pd.DataFrame],
    tickers: list[str],
    *,
    lookbacks: tuple[int, ...] = (1, 5, 20),
    alpha: float = 1.0,
    refit_every: int = 40,
) -> dict[str, np.ndarray]:
    """Causal rolling Ridge next-return forecast → cross-sectional rank score."""
    idx, mat = _align_closes(frames, tickers)
    closes = pd.DataFrame(mat, index=idx, columns=tickers)
    rets = closes.pct_change().fillna(0.0)
    n = len(idx)
    pred = np.zeros((n, len(tickers)), dtype=np.float64)
    # features: stacked lag returns across universe (shared model)
    feats = []
    for lb in lookbacks:
        feats.append(rets.shift(lb))
    X_all = pd.concat(feats, axis=1).fillna(0.0).to_numpy(np.float64)
    y_all = rets.shift(-1).fillna(0.0).to_numpy(np.float64)  # next ret; causal when predicting at i using X[i] fitted on <i
    min_train = max(80, max(lookbacks) + 20)
    model = None
    scaler = StandardScaler()
    for i in range(min_train, n - 1):
        if model is None or (i - min_train) % refit_every == 0:
            X_tr = X_all[:i]
            y_tr = y_all[:i].mean(axis=1)  # market mean target as regularizer base
            # multi-output: fit per ticker quickly via one shared design + separate Ridge
            Xs = scaler.fit_transform(X_tr)
            model = []
            for j in range(len(tickers)):
                r = Ridge(alpha=alpha)
                r.fit(Xs, y_all[:i, j])
                model.append(r)
        Xs_i = scaler.transform(X_all[i : i + 1])
        for j, r in enumerate(model):
            pred[i, j] = float(r.predict(Xs_i)[0])
    ranks = _rank_cs(pred)
    aligned = {t: ranks[:, j] for j, t in enumerate(tickers)}
    return _expand(aligned, idx, frames, tickers)


def signal_stochastic(frames: dict[str, pd.DataFrame], tickers: list[str], *, win: int = 14, lo: float = 20, hi: float = 80) -> dict[str, np.ndarray]:
    out = {}
    for t in tickers:
        h, l, c = _hlc(frames[t])
        hh = pd.Series(h).rolling(win, min_periods=win).max()
        ll = pd.Series(l).rolling(win, min_periods=win).min()
        stoch = 100 * (pd.Series(c) - ll) / (hh - ll).replace(0, np.nan)
        s = stoch.fillna(50).to_numpy(np.float64)
        side = np.where(s < lo, 1.0, np.where(s > hi, -1.0, 0.0))
        out[t] = score_from_side(side)
    return out


def signal_cci(frames: dict[str, pd.DataFrame], tickers: list[str], *, win: int = 20, thresh: float = 100) -> dict[str, np.ndarray]:
    out = {}
    for t in tickers:
        h, l, c = _hlc(frames[t])
        tp = (h + l + c) / 3.0
        s = pd.Series(tp)
        mu = s.rolling(win, min_periods=win).mean()
        md = (s - mu).abs().rolling(win, min_periods=win).mean()
        cci = ((s - mu) / (0.015 * md.replace(0, np.nan))).fillna(0.0).to_numpy(np.float64)
        side = np.where(cci < -thresh, 1.0, np.where(cci > thresh, -1.0, 0.0))
        out[t] = score_from_side(side)
    return out


def signal_roc(frames: dict[str, pd.DataFrame], tickers: list[str], *, win: int = 12) -> dict[str, np.ndarray]:
    idx, mat = _align_closes(frames, tickers)
    roc = pd.DataFrame(mat, index=idx, columns=tickers).pct_change(win).fillna(0.0).to_numpy(np.float64)
    ranks = _rank_cs(roc)
    aligned = {t: ranks[:, j] for j, t in enumerate(tickers)}
    return _expand(aligned, idx, frames, tickers)


SignalFn = Callable[..., dict[str, np.ndarray]]

# Catalog: name → (builder, default_param_space for random search)
SIGNAL_CATALOG: dict[str, dict[str, Any]] = {
    "macd": {
        "fn": signal_macd,
        "space": lambda rng: {"fast": rng.choice([8, 12, 16]), "slow": rng.choice([20, 26, 32]), "signal": rng.choice([7, 9, 12])},
    },
    "bbands_revert": {
        "fn": lambda frames, tickers, **kw: signal_bbands(frames, tickers, mode="revert", **kw),
        "space": lambda rng: {"win": rng.choice([15, 20, 30]), "k": rng.choice([1.5, 2.0, 2.5])},
    },
    "bbands_break": {
        "fn": lambda frames, tickers, **kw: signal_bbands(frames, tickers, mode="breakout", **kw),
        "space": lambda rng: {"win": rng.choice([15, 20, 30]), "k": rng.choice([1.5, 2.0, 2.5])},
    },
    "atr_breakout": {
        "fn": signal_atr_breakout,
        "space": lambda rng: {"win": rng.choice([14, 20, 30]), "mult": rng.choice([1.0, 1.5, 2.0, 2.5])},
    },
    "ou_zscore": {
        "fn": signal_ou_zscore,
        "space": lambda rng: {"win": rng.choice([20, 40, 60]), "entry": rng.choice([0.8, 1.0, 1.5, 2.0])},
    },
    "ewma_trend": {
        "fn": signal_ewma_trend,
        "space": lambda rng: {"fast": rng.choice([5, 10, 15]), "slow": rng.choice([30, 40, 60])},
    },
    "ts_mom": {
        "fn": signal_ts_mom,
        "space": lambda rng: {"win": rng.choice([20, 40, 60, 90, 120])},
    },
    "vol_adj_mom": {
        "fn": signal_vol_adj_mom,
        "space": lambda rng: {"win": rng.choice([40, 60, 90]), "vol_win": rng.choice([10, 20, 40])},
    },
    "cs_rev": {
        "fn": signal_cs_rev,
        "space": lambda rng: {"win": rng.choice([1, 3, 5, 10])},
    },
    "low_vol": {
        "fn": signal_low_vol,
        "space": lambda rng: {"win": rng.choice([10, 20, 40, 60])},
    },
    "pca_resid": {
        "fn": signal_pca_resid,
        "space": lambda rng: {"win": rng.choice([40, 60, 90]), "n_comp": rng.choice([1, 2])},
    },
    "ridge_forecast": {
        "fn": signal_ridge_forecast,
        "space": lambda rng: {
            "lookbacks": rng.choice([(1, 5, 20), (1, 3, 10), (5, 20, 60)]),
            "alpha": rng.choice([0.1, 1.0, 10.0]),
            "refit_every": rng.choice([20, 40, 80]),
        },
    },
    "stochastic": {
        "fn": signal_stochastic,
        "space": lambda rng: {"win": rng.choice([10, 14, 21]), "lo": rng.choice([15, 20, 25]), "hi": rng.choice([75, 80, 85])},
    },
    "cci": {
        "fn": signal_cci,
        "space": lambda rng: {"win": rng.choice([14, 20, 30]), "thresh": rng.choice([80, 100, 120])},
    },
    "roc": {
        "fn": signal_roc,
        "space": lambda rng: {"win": rng.choice([5, 12, 20, 40])},
    },
}
