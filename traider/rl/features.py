"""Causal single-ticker feature pipeline (no cross-sectional leakage)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.data.holdout import apply_holdout_to_full
from traider.data.moex import load_backup_ohlcv, load_ticker_ohlcv
from traider.features.v4 import FEATURE_COLS, build_features_v4
from traider.rl.alpha_signal import fit_predict_alpha_score

PRICE_COLS = ("open", "high", "low", "close", "volume")

MIN_TRAIN_BARS = 500
MIN_EVAL_BARS = 50  # shorter val/test windows are treated as missing

# Liquid TQBR names; all have 10m bars in data/moex_universe_backup.
DEFAULT_TOP10 = (
    "SBER",
    "LKOH",
    "GMKN",
    "NVTK",
    "PLZL",
    "MTSS",
    "MOEX",
    "NLMK",
    "CHMF",
    "TATN",
)

DEFAULT_TOP30 = DEFAULT_TOP10 + (
    "MAGN",
    "ALRS",
    "IRAO",
    "SIBN",
    "TATNP",
    "TRNFP",
    "PHOR",
    "MTLR",
    "AFLT",
    "AFKS",
    "RUAL",
    "POSI",
    "OZON",
    "YDEX",
    "X5",
    "FLOT",
    "SMLT",
    "MDMG",
    "SGZH",
    "T",
)


def _resample_minutes(df: pd.DataFrame, interval_minutes: int) -> pd.DataFrame:
    """Aggregate OHLCV bars to ``interval_minutes`` (clock-aligned)."""
    minutes = max(1, int(interval_minutes))
    work = df.copy()
    work["begin"] = pd.to_datetime(work["begin"])
    work = work.sort_values("begin").drop_duplicates("begin")
    out = (
        work.set_index("begin")
        .resample(f"{minutes}min", label="left", closed="left")
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        .dropna(subset=["open", "close"])
        .reset_index()
    )
    return out


def _base_fetch_interval(interval_minutes: int) -> int:
    """MOEX native base: 1m when target is finer / not a 10m multiple, else 10m."""
    m = max(1, int(interval_minutes))
    if m < 10 or m % 10 != 0:
        return 1
    return 10


def load_ohlcv(
    ticker: str,
    data_dir: str | Path,
    *,
    lookback_days: int = 900,
    interval_minutes: int = 60,
    data_as_of: str | None = None,
) -> pd.DataFrame:
    """Load TQBR OHLCV and resample to the requested train bar size.

    Cache policy: 10m parquet for multiples of 10; 1m parquet for 5/15m (etc.).
    Missing cache is filled from MOEX ISS native base.
    """
    data_dir = Path(data_dir)
    ticker = ticker.upper()
    minutes = max(1, int(interval_minutes))
    base_iv = _base_fetch_interval(minutes)

    raw = load_backup_ohlcv(ticker, data_dir, interval=base_iv)
    min_rows = 200 if base_iv == 10 else 80
    if raw is None or len(raw) < min_rows:
        extra_days = 0
        if data_as_of is not None:
            cutoff = pd.Timestamp(data_as_of)
            if cutoff.tz is None:
                cutoff = cutoff.tz_localize("Europe/Moscow")
            extra_days = max(0, (pd.Timestamp.now(tz=cutoff.tz) - cutoff).days + 1)
        raw = load_ticker_ohlcv(
            ticker,
            interval=base_iv,
            lookback_days=int(lookback_days) + extra_days,
            data_dir=data_dir,
        )

    df = raw.copy()
    df["begin"] = pd.to_datetime(df["begin"])
    df = df.sort_values("begin").drop_duplicates("begin")
    if data_as_of is not None:
        requested_end = pd.Timestamp(data_as_of)
        tz = df["begin"].dt.tz
        if requested_end.tz is None and tz is not None:
            requested_end = requested_end.tz_localize("Europe/Moscow").tz_convert(tz)
        elif requested_end.tz is not None and tz is None:
            requested_end = requested_end.tz_convert("Europe/Moscow").tz_localize(None)
        df = df.loc[df["begin"] <= requested_end]
        if df.empty or df["begin"].iloc[-1] != requested_end:
            raise RuntimeError(f"RL snapshot end {data_as_of} for {ticker} is unavailable")
    end = df["begin"].max()
    start = end - pd.Timedelta(days=int(lookback_days))
    df = df.loc[df["begin"] >= start].reset_index(drop=True)

    if minutes != base_iv:
        df = _resample_minutes(df, minutes)
    df = df.reset_index(drop=True)
    df.attrs["data_as_of"] = end.isoformat()
    return df


def build_dataset(ohlcv: pd.DataFrame, *, bar_minutes: int | None = None) -> pd.DataFrame:
    """Feature frame indexed by timestamp with FEATURE_COLS + prices."""
    feat = build_features_v4(ohlcv, bar_minutes=bar_minutes)
    src = ohlcv.copy()
    if "begin" in src.columns:
        src = src.set_index(pd.to_datetime(src["begin"]))
    for col in PRICE_COLS:
        if col not in feat.columns:
            feat[col] = src[col].reindex(feat.index).astype(float)

    cols = list(FEATURE_COLS) + list(PRICE_COLS)
    missing = [c for c in cols if c not in feat.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    return feat.loc[:, cols].replace([np.inf, -np.inf], np.nan).dropna()


def standardize_causal(features: np.ndarray) -> np.ndarray:
    """Expanding z-score at bar t using statistics of bars < t only."""
    x = np.asarray(features, dtype=np.float64)
    n, d = x.shape
    csum = np.cumsum(x, axis=0)
    csum2 = np.cumsum(x * x, axis=0)
    counts = np.arange(1, n + 1, dtype=np.float64)[:, None]
    mean = csum / counts
    var = np.maximum(csum2 / counts - mean * mean, 1e-8)
    std = np.sqrt(var)
    mean_prev = np.vstack([np.zeros((1, d)), mean[:-1]])
    std_prev = np.vstack([np.ones((1, d)), std[:-1]])
    out = (x - mean_prev) / np.clip(std_prev, 1e-6, None)
    return np.clip(out, -10.0, 10.0).astype(np.float32)


def pack_arrays(
    frame: pd.DataFrame, *, alpha_score: np.ndarray | None = None
) -> dict[str, np.ndarray | pd.DatetimeIndex]:
    """Standardize features on the full causal series; optionally add alpha."""
    xs = standardize_causal(frame.loc[:, list(FEATURE_COLS)].to_numpy(dtype=np.float64))
    if alpha_score is not None:
        a = np.asarray(alpha_score, dtype=np.float32).reshape(-1, 1)
        if a.shape[0] != xs.shape[0]:
            raise ValueError("alpha_score length mismatch")
        # score in [0, 1] -> centered [-2, 2]
        a_feat = np.clip((a - 0.5) * 4.0, -10.0, 10.0)
        xs = np.concatenate([xs, a_feat], axis=1)
    return {
        "features": xs,
        "open": frame["open"].to_numpy(dtype=np.float64),
        "close": frame["close"].to_numpy(dtype=np.float64),
        "volume": frame["volume"].to_numpy(dtype=np.float64),
        "index": pd.DatetimeIndex(frame.index),
    }


def _slice_pack(
    packed: dict[str, np.ndarray | pd.DatetimeIndex],
    frame: pd.DataFrame,
    part: pd.DataFrame | None,
    *,
    min_bars: int,
) -> dict[str, np.ndarray | pd.DatetimeIndex] | None:
    if part is None or len(part) < min_bars:
        return None
    idx = frame.index.get_indexer(part.index)
    if np.any(idx < 0):
        raise RuntimeError("split rows missing from full feature frame")
    return {k: v[idx] for k, v in packed.items()}


def split_train_val_test(
    frame: pd.DataFrame,
    *,
    holdout_months: int = 6,
    val_months: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    """Train / validation / frozen test (holdout) calendar split."""
    trainable, test_df = apply_holdout_to_full(frame, holdout_months)
    if val_months <= 0:
        return trainable, None, test_df
    train_df, val_df = apply_holdout_to_full(trainable, val_months)
    return train_df, val_df, test_df


def prepare_rl_packs(
    ticker: str,
    data_dir: str | Path,
    *,
    lookback_days: int = 900,
    interval_minutes: int = 60,
    holdout_months: int = 6,
    val_months: int = 3,
    use_alpha: bool = True,
    data_as_of: str | None = None,
) -> dict[str, Any]:
    """Load data, optional alpha channel, return train/val/test packs."""
    ohlcv = load_ohlcv(
        ticker,
        data_dir,
        lookback_days=lookback_days,
        interval_minutes=interval_minutes,
        data_as_of=data_as_of,
    )
    frame = build_dataset(ohlcv, bar_minutes=interval_minutes)
    train_df, val_df, test_df = split_train_val_test(
        frame, holdout_months=holdout_months, val_months=val_months
    )
    if len(train_df) < MIN_TRAIN_BARS:
        raise RuntimeError(f"insufficient train bars for {ticker}: {len(train_df)}")

    alpha = fit_predict_alpha_score(frame, train_df) if use_alpha else None
    packed = pack_arrays(frame, alpha_score=alpha)
    return {
        "frame": frame,
        "data_as_of": ohlcv.attrs["data_as_of"],
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "train": _slice_pack(packed, frame, train_df, min_bars=1),
        "val": _slice_pack(packed, frame, val_df, min_bars=MIN_EVAL_BARS),
        "test": _slice_pack(packed, frame, test_df, min_bars=MIN_EVAL_BARS),
        "alpha": alpha is not None,
    }
