"""Build alpha panel from feature store v4 + ATR triple-barrier labels."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.data.holdout import holdout_cut_ts
from traider.data.moex import load_ticker_ohlcv
from traider.features.v4 import FEATURE_COLS, FEATURE_VERSION, add_cross_sectional_ranks, build_features_v4
from traider.labels.triple_barrier import atr_barrier_labels, uniqueness_weights
from traider.logutil import get_logger

log = get_logger("traider.alpha.panel")


def _ohlcv_end_ts(raw: pd.DataFrame) -> pd.Timestamp | None:
    if raw is None or len(raw) == 0:
        return None
    if "begin" in raw.columns:
        return pd.Timestamp(pd.to_datetime(raw["begin"]).max())
    if isinstance(raw.index, pd.DatetimeIndex):
        return pd.Timestamp(raw.index.max())
    return None


def _peek_raw_end(ticker: str, data_dir: Path) -> pd.Timestamp | None:
    """Cheap end-of-series check via local 10m backup (begin column only)."""
    backup = data_dir / "moex_universe_backup" / "parquet" / f"{ticker}_10m.parquet"
    if not backup.exists():
        return None
    try:
        raw = pd.read_parquet(backup, columns=["begin"])
        return _ohlcv_end_ts(raw)
    except Exception:
        return None


def build_or_load_ticker_features(
    ticker: str,
    data_dir: Path,
    *,
    lookback_days: int,
    store_root: Path | None = None,
    max_lag: pd.Timedelta | None = pd.Timedelta(minutes=20),
    force: bool = False,
) -> pd.DataFrame:
    """Load cached v4 features, rebuilding when OHLCV has moved ahead of the cache.

    ``max_lag`` — rebuild if raw/backup end is more than this past feature end.
    Pass ``max_lag=None`` to keep the old “cache forever” behaviour (training).
    """
    store = store_root or (data_dir / "feature_store" / FEATURE_VERSION)
    path = store / f"{ticker}.parquet"
    cached: pd.DataFrame | None = None
    if path.exists() and not force:
        try:
            cached = pd.read_parquet(path)
        except Exception as e:
            log.warning("feature cache read failed %s: %s", ticker, e)
            cached = None

    stale = force or cached is None or len(cached) == 0
    if not stale and max_lag is not None and cached is not None:
        try:
            feat_end = pd.Timestamp(cached.index.max())
            feat_start = pd.Timestamp(cached.index.min())
            raw_end = _peek_raw_end(ticker, data_dir)
            # Wall clock: backup peek alone is not enough — peers stay frozen until
            # something calls load_ticker_ohlcv (MOEX extend). If features/backup lag
            # calendar time, force a reload path.
            now = pd.Timestamp.utcnow().tz_localize(None)
            wall_lag = pd.Timedelta(days=5)
            backup_lagging = raw_end is None or raw_end < (now - wall_lag)
            feat_lagging = feat_end < (now - wall_lag)
            raw_ahead = raw_end is not None and raw_end > feat_end + max_lag
            # Requested lookback longer than cached span → rebuild from OHLCV.
            want_start = now - pd.Timedelta(days=int(lookback_days) + 5)
            cache_too_short = feat_start > want_start + pd.Timedelta(days=30)
            if raw_ahead or (feat_lagging and backup_lagging) or cache_too_short:
                stale = True
                log.info(
                    "feature cache stale ticker=%s feat_start=%s feat_end=%s "
                    "raw_end=%s raw_ahead=%s wall_lag=%s short=%s",
                    ticker,
                    feat_start,
                    feat_end,
                    raw_end,
                    raw_ahead,
                    feat_lagging and backup_lagging,
                    cache_too_short,
                )
        except Exception as e:
            log.warning("feature staleness check failed %s: %s", ticker, e)

    if not stale and cached is not None:
        return cached

    # load_ticker_ohlcv extends stale local backup via MOEX when needed
    raw = load_ticker_ohlcv(
        ticker, interval=10, lookback_days=lookback_days, data_dir=data_dir
    )
    feats = build_features_v4(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(path)
    return feats


def build_alpha_panel_v4(
    tickers: list[str],
    data_dir: str | Path,
    *,
    lookback_days: int = 900,
    pt_atr: float = 2.0,
    sl_atr: float = 1.0,
    max_horizon: int = 54,
    holdout_months: int = 6,
    max_rows_per_ticker: int | None = 80_000,
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    chunks: list[pd.DataFrame] = []
    for t in tickers:
        try:
            df = build_or_load_ticker_features(
                t, data_dir, lookback_days=lookback_days, max_lag=None
            )
        except Exception as e:
            log.warning("skip_ticker", extra={"ticker": t})
            log.warning("%s: %s", t, e)
            continue
        if len(df) < max_horizon + 200:
            continue
        if max_rows_per_ticker and len(df) > max_rows_per_ticker:
            df = df.iloc[-max_rows_per_ticker:].copy()
        lab = atr_barrier_labels(
            df["close"].to_numpy(),
            df["atr"].to_numpy(),
            pt_atr=pt_atr,
            sl_atr=sl_atr,
            max_horizon=max_horizon,
        )
        # drop incomplete horizon tail
        usable = len(df) - max_horizon
        part = df.iloc[:usable].copy()
        part["y"] = (lab["label"].to_numpy()[:usable] == 1).astype(np.float32)
        part["ret_at_exit"] = lab["ret_at_exit"].to_numpy()[:usable]
        part["bars_held"] = lab["bars_held"].to_numpy()[:usable]
        part["sample_w"] = uniqueness_weights(part["bars_held"].to_numpy(), usable)
        part["ticker"] = t
        chunks.append(part)
        log.info(
            "panel_ticker rows=%s pos=%.4f",
            len(part),
            float(part["y"].mean()),
            extra={"ticker": t},
        )

    if not chunks:
        raise RuntimeError("alpha panel empty")

    panel = pd.concat(chunks, axis=0).sort_index()
    panel = add_cross_sectional_ranks(panel)
    feat_cols = [c for c in FEATURE_COLS if c in panel.columns]
    feat_cols += [c for c in panel.columns if c.startswith("cs_rank_")]

    cut = holdout_cut_ts(pd.DatetimeIndex(panel.index), holdout_months)
    if cut is not None:
        mask = panel.index >= cut
        in_holdout = np.asarray(mask, dtype=bool)
    else:
        in_holdout = np.zeros(len(panel), dtype=bool)

    X = panel[feat_cols].to_numpy(np.float32)
    y = panel["y"].to_numpy(np.float32)
    w = panel["sample_w"].to_numpy(np.float64)
    ret = panel["ret_at_exit"].to_numpy(np.float64)
    return {
        "X": X,
        "y": y,
        "w": w,
        "ret": ret,
        "feat_cols": feat_cols,
        "in_holdout": in_holdout,
        "panel": panel,
        "meta": {
            "feature_version": FEATURE_VERSION,
            "pt_atr": pt_atr,
            "sl_atr": sl_atr,
            "max_horizon": max_horizon,
            "holdout_cut": str(cut) if cut is not None else None,
            "tickers": tickers,
            "n_rows": int(len(panel)),
            "pos_rate": float(y.mean()),
        },
    }
