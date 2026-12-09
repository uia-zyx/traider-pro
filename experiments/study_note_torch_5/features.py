"""Causal OHLCV features from the note (no AlgoPack / no traider)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_NAMES = [
    "log_ret",
    "log_ret_atr",
    "vol_z60",
    "vwap_dev_atr",
    "hl_range_atr",
    "co_ret",
    "rv20",
    "mom12",
]


def _load_ticker(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "begin" in df.columns:
        df = df.copy()
        df["begin"] = pd.to_datetime(df["begin"])
        df = df.set_index("begin")
    df = df.sort_index()
    need = ["open", "high", "low", "close", "volume"]
    for c in need:
        if c not in df.columns:
            raise ValueError(f"{path.name}: missing {c}")
    return df[need].astype(np.float64)


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    prev = close.shift(1)
    tr = pd.concat(
        [(high - low).abs(), (high - prev).abs(), (low - prev).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _features_one(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    vol = df["volume"].astype(np.float64)
    atr = _atr(high, low, close).replace(0, np.nan)
    log_ret = np.log(close / close.shift(1))
    # session-ish VWAP proxy: expanding typical price * vol / cum vol within day
    tp = (high + low + close) / 3.0
    day = close.index.normalize() if isinstance(close.index, pd.DatetimeIndex) else None
    if day is not None:
        cum_pv = (tp * vol).groupby(day).cumsum()
        cum_v = vol.groupby(day).cumsum().replace(0, np.nan)
        vwap = cum_pv / cum_v
    else:
        vwap = (tp * vol).rolling(48, min_periods=10).sum() / vol.rolling(
            48, min_periods=10
        ).sum().replace(0, np.nan)
    vol_mu = vol.rolling(60, min_periods=30).mean()
    vol_sd = vol.rolling(60, min_periods=30).std().replace(0, np.nan)
    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "log_ret_atr": log_ret / (atr / close),
            "vol_z60": (vol - vol_mu) / vol_sd,
            "vwap_dev_atr": (close - vwap) / atr,
            "hl_range_atr": (high - low) / atr,
            "co_ret": (close - open_) / (open_ + 1e-8),
            "rv20": log_ret.rolling(20, min_periods=10).std(),
            "mom12": np.log(close / close.shift(12)),
        },
        index=df.index,
    )
    return out.replace([np.inf, -np.inf], np.nan)


def build_panel(
    data_dir: Path,
    tickers: list[str],
) -> tuple[np.ndarray, np.ndarray, list[pd.Timestamp], list[str]]:
    """Return features (T,N,F), prices (T,N), index, tickers_ok."""
    frames: dict[str, pd.DataFrame] = {}
    feats: dict[str, pd.DataFrame] = {}
    for t in tickers:
        path = None
        for cand in (
            data_dir / f"{t}_10m.parquet",
            data_dir / "parquet" / f"{t}_10m.parquet",
            data_dir / "moex_universe_backup" / "parquet" / f"{t}_10m.parquet",
        ):
            if cand.exists():
                path = cand
                break
        if path is None:
            raise FileNotFoundError(f"no 10m parquet for {t} under {data_dir}")
        raw = _load_ticker(path)
        frames[t] = raw
        feats[t] = _features_one(raw)

    # Common timeline
    idx = None
    for t in tickers:
        ix = frames[t].index
        idx = ix if idx is None else idx.intersection(ix)
    idx = idx.sort_values()
    # Drop warm-up NaNs
    feat_mat = []
    price_mat = []
    ok = []
    for t in tickers:
        f = feats[t].reindex(idx)
        p = frames[t].reindex(idx)["close"]
        if f.isna().mean().mean() > 0.3:
            continue
        feat_mat.append(f.to_numpy(np.float32))
        price_mat.append(p.to_numpy(np.float64))
        ok.append(t)
    if len(ok) < 2:
        raise RuntimeError("need ≥2 aligned tickers")
    # (T, N, F)
    X = np.stack(feat_mat, axis=1)
    P = np.stack(price_mat, axis=1)
    # Drop rows with any NaN across assets/features
    row_ok = np.isfinite(X).all(axis=(1, 2)) & np.isfinite(P).all(axis=1)
    X = X[row_ok]
    P = P[row_ok]
    times = list(idx[row_ok])
    # Causal per-feature z-score with expanding mean/std (no future leak)
    T, N, F = X.shape
    out = np.zeros_like(X)
    for j in range(F):
        for i in range(N):
            series = X[:, i, j]
            # expanding, shift by 1 so current bar not in stats
            s = pd.Series(series)
            mu = s.expanding(min_periods=50).mean().shift(1)
            sd = s.expanding(min_periods=50).std().shift(1).replace(0, np.nan)
            z = ((s - mu) / sd).to_numpy(np.float32)
            out[:, i, j] = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    # Clip
    out = np.clip(out, -5.0, 5.0)
    # Drop first 60 bars (stats warm-up)
    warm = 60
    return out[warm:], P[warm:], times[warm:], ok
