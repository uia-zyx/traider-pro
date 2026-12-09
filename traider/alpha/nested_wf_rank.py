"""Nested walk-forward: multi-horizon rank refit → meta-size → z_sigma."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from traider.alpha.meta_label import fit_meta_labeler
from traider.alpha.panel_v4 import build_or_load_ticker_features
from traider.alpha.train_rank import _fit_regressor, _predict, _rank_ic
from traider.eval.walk_forward import expanding_train_val_test_cuts
from traider.features.v4 import FEATURE_COLS, add_cross_sectional_ranks
from traider.logutil import get_logger
from traider.portfolio.engine import PortfolioEngine, backtest_alpha_portfolio

log = get_logger("traider.alpha.nested_wf_rank")

DEFAULT_HORIZONS = (54,)


def _feature_panel(
    tickers: list[str],
    data_dir: Path,
    *,
    lookback_days: int,
    max_horizon: int,
) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    for t in tickers:
        try:
            df = build_or_load_ticker_features(
                t,
                data_dir,
                lookback_days=lookback_days,
                max_lag=pd.Timedelta(days=1),
                force=False,
            )
        except Exception as e:
            log.warning("skip %s: %s", t, e)
            continue
        if len(df) < max_horizon + 200:
            continue
        part = df.copy()
        part["ticker"] = t
        close = part["close"].astype(float)
        for h in sorted({int(max_horizon), *DEFAULT_HORIZONS}):
            part[f"fwd_ret_{h}"] = close.shift(-h) / close - 1.0
        usable = len(part) - int(max_horizon)
        chunks.append(part.iloc[:usable])
    if not chunks:
        raise RuntimeError("empty feature panel")
    panel = pd.concat(chunks, axis=0).sort_index()
    panel = add_cross_sectional_ranks(panel)
    return panel


def _labels_for_horizon(
    panel: pd.DataFrame,
    horizon: int,
    *,
    vol_scale: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    col = f"fwd_ret_{int(horizon)}"
    if col not in panel.columns:
        raise KeyError(col)
    fwd = panel[col].astype(float)
    y_ret = fwd - panel.groupby(level=0)[col].transform("mean")
    if vol_scale and "atr_n" in panel.columns:
        atr = panel["atr_n"].astype(float).clip(lower=1e-4)
        y_ret = y_ret / atr
    y_rank = y_ret.groupby(level=0).rank(pct=True)
    return y_ret.to_numpy(np.float64), y_rank.to_numpy(np.float64)


def _cs_rank_scores(scores: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Cross-sectional percentile rank of scores at each timestamp."""
    df = pd.DataFrame({"s": scores, "t": times})
    return df.groupby("t")["s"].rank(pct=True).to_numpy(np.float64)


def _panel_frames_scores(
    panel: pd.DataFrame, scores: np.ndarray
) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray]]:
    part = panel.copy()
    part = part.assign(score=scores)
    frames: dict[str, pd.DataFrame] = {}
    out_scores: dict[str, np.ndarray] = {}
    drop_cols = ["ticker", "score", "y_ret", "y_rank", "fwd_ret"] + [
        c for c in part.columns if c.startswith("fwd_ret_")
    ]
    for t, g in part.groupby("ticker", sort=False):
        frames[str(t)] = g.drop(columns=drop_cols, errors="ignore")
        out_scores[str(t)] = g["score"].to_numpy(np.float64)
    return frames, out_scores


def _meta_from_val(
    X_va: np.ndarray,
    p_va: np.ndarray,
    y_ret_va: np.ndarray,
    times_va: np.ndarray,
) -> Any | None:
    """Fit meta-labeler: side = score vs CS median; success = aligned residual ret."""
    df = pd.DataFrame({"p": p_va, "y": y_ret_va, "t": times_va})
    med = df.groupby("t")["p"].transform("median")
    side = np.sign(df["p"].to_numpy() - med.to_numpy())
    side[side == 0] = 1.0
    success = ((side * df["y"].to_numpy()) > 0).astype(np.int64)
    # Need both classes
    if success.sum() < 50 or (1 - success).sum() < 50:
        return None
    try:
        return fit_meta_labeler(X_va, success, side, min_samples=200)
    except Exception as e:
        log.info("meta fit skipped: %s", e)
        return None


def run_nested_wf_rank(
    tickers: list[str],
    data_dir: str | Path,
    *,
    lookback_days: int = 1500,
    horizon: int = 54,
    horizons: Sequence[int] | None = None,
    train_months: int = 12,
    val_months: int = 2,
    test_months: int = 1,
    step_months: int = 1,
    max_folds: int | None = None,
    exclude_holdout_from: str | None = "2026-06-01",
    use_meta: bool = False,
    weight_eps: float = 0.12,
    fee_rate: float = 0.0003,
    min_cs_score_std: float = 0.0,
    max_w: float = 0.20,
    vol_scale_labels: bool = True,
) -> dict[str, Any]:
    """Refit multi-horizon ranking alpha each fold; evaluate z_sigma on test month."""
    data_dir = Path(data_dir)
    hs = tuple(int(h) for h in (horizons or DEFAULT_HORIZONS))
    max_h = max(int(horizon), *hs)
    panel = _feature_panel(
        tickers, data_dir, lookback_days=lookback_days, max_horizon=max_h
    )
    if exclude_holdout_from:
        panel = panel.loc[panel.index < pd.Timestamp(exclude_holdout_from)]
    if panel.empty:
        raise RuntimeError("empty panel after holdout cut")

    # Primary label horizon for IC reporting
    y_ret_primary, y_rank_primary = _labels_for_horizon(
        panel, horizon, vol_scale=vol_scale_labels
    )
    ok = np.isfinite(y_rank_primary)
    panel = panel.loc[ok].copy()
    y_ret_primary = y_ret_primary[ok]
    y_rank_primary = y_rank_primary[ok]

    feat_cols = [c for c in FEATURE_COLS if c in panel.columns]
    feat_cols += [c for c in panel.columns if c.startswith("cs_rank_")]
    X = panel[feat_cols].to_numpy(np.float32)
    times = pd.DatetimeIndex(panel.index)

    # Precompute labels per horizon aligned to filtered panel
    y_rank_h: dict[int, np.ndarray] = {}
    y_ret_h: dict[int, np.ndarray] = {}
    for h in hs:
        yr, yk = _labels_for_horizon(panel, h, vol_scale=vol_scale_labels)
        y_ret_h[h] = yr
        y_rank_h[h] = yk

    folds = expanding_train_val_test_cuts(
        times,
        train_months=train_months,
        val_months=val_months,
        test_months=test_months,
        step_months=step_months,
        embargo=pd.Timedelta(minutes=10 * max_h),
    )
    if max_folds is not None:
        folds = folds[: int(max_folds)]

    fold_rows: list[dict[str, Any]] = []
    for fi, fold in enumerate(folds):
        tr_mask = (times >= fold["train_start"]) & (times < fold["train_end"])
        va_mask = (times >= fold["val_start"]) & (times < fold["val_end"])
        te_mask = (times >= fold["test_start"]) & (times < fold["test_end"])
        tr = np.where(tr_mask)[0]
        va = np.where(va_mask)[0]
        te = np.where(te_mask)[0]
        if len(tr) < 2000 or len(va) < 200 or len(te) < 100:
            log.info("skip fold %s: small windows tr=%s va=%s te=%s", fi, len(tr), len(va), len(te))
            continue

        # Ensemble: average CS-ranks of per-horizon predictions
        p_va_ranks = []
        p_te_ranks = []
        for h in hs:
            tr_h = tr[np.isfinite(y_rank_h[h][tr])]
            va_h = va[np.isfinite(y_rank_h[h][va])]
            if len(tr_h) < 1500 or len(va_h) < 150:
                continue
            model, backend = _fit_regressor(
                X[tr_h], y_rank_h[h][tr_h], X[va_h], y_rank_h[h][va_h]
            )
            p_va_ranks.append(
                _cs_rank_scores(_predict(model, backend, X[va]), times[va].to_numpy())
            )
            p_te_ranks.append(
                _cs_rank_scores(_predict(model, backend, X[te]), times[te].to_numpy())
            )
        if not p_te_ranks:
            continue
        p_va = np.mean(np.stack(p_va_ranks, axis=0), axis=0)
        p_te = np.mean(np.stack(p_te_ranks, axis=0), axis=0)

        val_ic = _rank_ic(y_rank_primary[va], p_va, times[va].to_numpy())
        test_ic = _rank_ic(y_rank_primary[te], p_te, times[te].to_numpy())

        meta_scores: dict[str, np.ndarray] | None = None
        use_meta_size = False
        if use_meta:
            meta = _meta_from_val(X[va], p_va, y_ret_primary[va], times[va].to_numpy())
            if meta is not None:
                # Side on test from ensemble score vs CS median
                df_te = pd.DataFrame({"p": p_te, "t": times[te].to_numpy()})
                med = df_te.groupby("t")["p"].transform("median")
                side_te = np.sign(df_te["p"].to_numpy() - med.to_numpy())
                side_te[side_te == 0] = 1.0
                proba = meta.predict_proba(X[te], side=side_te)[:, 1]
                test_panel_meta = panel.iloc[te].copy()
                test_panel_meta = test_panel_meta.assign(meta_p=proba)
                meta_scores = {}
                for t, g in test_panel_meta.groupby("ticker", sort=False):
                    meta_scores[str(t)] = g["meta_p"].to_numpy(np.float64)
                use_meta_size = True

        test_panel = panel.iloc[te]
        frames, scores = _panel_frames_scores(test_panel, p_te)
        tickers_ok = [t for t in tickers if t in frames and t in scores]
        eng = PortfolioEngine(
            weight_mode="z_sigma",
            leverage=1.0,
            max_w=float(max_w),
            ignore_regime=True,
            rebalance_every=int(horizon),
            fee_rate=float(fee_rate),
            weight_eps=float(weight_eps),
            allow_short=True,
            use_meta_size=use_meta_size,
            meta_enter_th=0.52,
            min_cs_score_std=float(min_cs_score_std),
        )
        try:
            bt = backtest_alpha_portfolio(
                frames,
                scores,
                tickers=tickers_ok,
                engine=eng,
                meta_scores=meta_scores,
            )
        except Exception as e:
            fold_rows.append(
                {
                    "fold": fi,
                    "test_start": str(fold["test_start"]),
                    "test_end": str(fold["test_end"]),
                    "val_rank_ic": val_ic,
                    "test_rank_ic": test_ic,
                    "error": str(e),
                }
            )
            continue
        fold_rows.append(
            {
                "fold": fi,
                "test_start": str(fold["test_start"]),
                "test_end": str(fold["test_end"]),
                "val_rank_ic": val_ic,
                "test_rank_ic": test_ic,
                "ret": bt.get("ret"),
                "sharpe": bt.get("sharpe"),
                "max_dd": bt.get("max_dd"),
                "n_trades": bt.get("n_trades"),
                "n_tickers": len(tickers_ok),
                "use_meta": use_meta_size,
            }
        )
        log.info(
            "fold=%s test=%s..%s ic=%.3f ret=%.3f sharpe=%.2f meta=%s trades=%s",
            fi,
            fold["test_start"].date(),
            fold["test_end"].date(),
            test_ic,
            bt.get("ret") or 0.0,
            bt.get("sharpe") or 0.0,
            use_meta_size,
            bt.get("n_trades"),
        )

    rets = [float(r["ret"]) for r in fold_rows if r.get("ret") is not None]
    sharpes = [float(r["sharpe"]) for r in fold_rows if r.get("sharpe") is not None]
    ics = [float(r["test_rank_ic"]) for r in fold_rows if r.get("test_rank_ic") is not None]
    return {
        "n_folds": len(fold_rows),
        "mean_ret": float(np.mean(rets)) if rets else None,
        "median_ret": float(np.median(rets)) if rets else None,
        "frac_positive": float(np.mean(np.array(rets) > 0)) if rets else None,
        "mean_sharpe": float(np.mean(sharpes)) if sharpes else None,
        "mean_test_rank_ic": float(np.mean(ics)) if ics else None,
        "criterion_sharpe_ge_1": bool(sharpes and float(np.mean(sharpes)) >= 1.0),
        "folds": fold_rows,
        "params": {
            "train_months": train_months,
            "val_months": val_months,
            "test_months": test_months,
            "horizon": horizon,
            "horizons": list(hs),
            "use_meta": use_meta,
            "weight_eps": weight_eps,
            "fee_rate": fee_rate,
            "min_cs_score_std": min_cs_score_std,
            "max_w": max_w,
            "exclude_holdout_from": exclude_holdout_from,
            "tickers": tickers,
        },
    }
