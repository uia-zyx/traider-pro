"""Nested walk-forward: multi-horizon rank refit → meta-size → z_sigma."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from traider.alpha.meta_label import fit_meta_labeler
from traider.alpha.rank_labels import build_rank_panel, rank_labels
from traider.alpha.train_rank import _fit_regressor, _predict, _rank_ic
from traider.backtest.selection import validation_score
from traider.data.holdout import holdout_cut_ts
from traider.eval.metrics import daily_equity_returns, sharpe_from_returns, trailing_year_performance
from traider.eval.walk_forward import expanding_train_val_test_cuts
from traider.features.v4 import FEATURE_COLS
from traider.logutil import get_logger
from traider.portfolio.engine import PortfolioEngine, backtest_alpha_portfolio

log = get_logger("traider.alpha.nested_wf_rank")

INITIAL_CAPITAL = 1_000_000.0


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
        c for c in part.columns if c.startswith(("fwd_ret_", "fwd_end_"))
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
    exclude_holdout_from: str | None = None,
    holdout_months: int = 6,
    use_meta: bool = False,
    weight_eps: float = 0.12,
    fee_rate: float = 0.0003,
    slippage: float = 0.0001,
    overnight_borrow_rate: float = 0.20,
    overnight_short_rate: float = 0.10,
    min_cs_score_std: float = 0.0,
    max_w: float = 0.20,
    vol_scale_labels: bool = True,
) -> dict[str, Any]:
    """Refit multi-horizon ranking alpha each fold; evaluate z_sigma on test month."""
    data_dir = Path(data_dir)
    tickers = list(dict.fromkeys(tickers))
    hs = tuple(dict.fromkeys(int(h) for h in (horizons or (horizon,))))
    all_horizons = tuple(sorted({int(horizon), *hs}))
    if min(all_horizons) < 1:
        raise ValueError("ranking horizons must be positive")
    if min(train_months, val_months, test_months) < 1 or step_months < test_months:
        raise ValueError("nested walk-forward requires positive windows and disjoint test folds")
    panel = build_rank_panel(
        tickers, data_dir, lookback_days=lookback_days, horizons=all_horizons
    )
    cutoff = pd.Timestamp(exclude_holdout_from) if exclude_holdout_from else holdout_cut_ts(
        panel.index, holdout_months
    )
    if cutoff is None and holdout_months > 0:
        raise RuntimeError("market history is too short for the requested reserved holdout")
    if cutoff is not None:
        panel = panel.loc[panel.index < cutoff]
    if panel.empty:
        raise RuntimeError("empty panel after holdout cut")

    feat_cols = [c for c in FEATURE_COLS if c in panel.columns]
    feat_cols += [c for c in panel.columns if c.startswith("cs_rank_")]
    X = panel[feat_cols].to_numpy(np.float32)
    times = pd.DatetimeIndex(panel.index)

    labels = {
        h: rank_labels(panel, h, vol_scale=vol_scale_labels) for h in all_horizons
    }
    y_ret_primary, y_rank_primary, primary_end = labels[horizon]

    folds = expanding_train_val_test_cuts(
        times,
        train_months=train_months,
        val_months=val_months,
        test_months=test_months,
        step_months=step_months,
    )
    if max_folds is not None:
        folds = folds[: int(max_folds)]

    engine_params = {
        "weight_mode": "z_sigma",
        "leverage": 1.0,
        "max_w": max_w,
        "ignore_regime": True,
        "fee_rate": fee_rate,
        "slippage": slippage,
        "overnight_borrow_rate": overnight_borrow_rate,
        "overnight_short_rate": overnight_short_rate,
        "meta_enter_th": 0.52,
        "min_cs_score_std": min_cs_score_std,
    }
    fold_rows: list[dict[str, Any]] = []
    daily_paths: list[np.ndarray] = []
    stitched_values: list[np.ndarray] = []
    stitched_days: list[np.ndarray] = []
    previous_test_end = None
    for fi, fold in enumerate(folds):
        row = {"fold": fi, **{key: ts.isoformat() for key, ts in fold.items()}}
        tr = np.flatnonzero((times >= fold["train_start"]) & (times < fold["train_end"]))
        va = np.flatnonzero((times >= fold["val_start"]) & (times < fold["val_end"]))
        te = np.flatnonzero((times >= fold["test_start"]) & (times < fold["test_end"]))
        va_known = primary_end[va] < fold["test_start"]
        te_known = primary_end[te] < fold["test_end"]
        if len(tr) < 2000 or va_known.sum() < 200 or len(te) < 100:
            fold_rows.append({**row, "error": "Insufficient train, validation or test rows"})
            continue

        p_va_ranks = []
        p_te_ranks = []
        horizon_fits = []
        for h in hs:
            _, target, label_end = labels[h]
            tr_h = tr[label_end[tr] < fold["val_start"]]
            if len(tr_h) < 1500:
                continue
            model, backend = _fit_regressor(X[tr_h], target[tr_h])
            horizon_fits.append(
                {"horizon": h, "backend": backend, "n_train": len(tr_h),
                 "train_label_end": label_end[tr_h].max().isoformat()}
            )
            p_va_ranks.append(_cs_rank_scores(_predict(model, backend, X[va]), times[va].to_numpy()))
            p_te_ranks.append(_cs_rank_scores(_predict(model, backend, X[te]), times[te].to_numpy()))
        if not p_te_ranks:
            fold_rows.append({**row, "error": "Insufficient purged labels to fit a horizon"})
            continue
        p_va = np.mean(np.stack(p_va_ranks), axis=0)
        p_te = np.mean(np.stack(p_te_ranks), axis=0)

        val_ic = _rank_ic(y_rank_primary[va][va_known], p_va[va_known], times[va][va_known])
        test_ic = _rank_ic(y_rank_primary[te][te_known], p_te[te_known], times[te][te_known])
        row.update(val_rank_ic=val_ic, test_rank_ic=test_ic, horizon_fits=horizon_fits)

        val_frames, val_scores = _panel_frames_scores(panel.iloc[va], p_va)
        frames, scores = _panel_frames_scores(panel.iloc[te], p_te)
        missing = [t for t in tickers if t not in val_frames or t not in frames]
        if missing:
            fold_rows.append({**row, "error": "Selected universe lacks complete fold coverage",
                              "missing_tickers": missing})
            continue

        # Pick an allocation before the test using net validation Sharpe and drawdown.
        candidates = [
            {"rebalance_every": bars, "weight_eps": eps, "allow_short": True}
            for bars in (horizon, 2 * horizon)
            for eps in dict.fromkeys((weight_eps, weight_eps / 2))
        ]
        allocation = candidates[0]
        best_score = None
        for candidate in candidates:
            try:
                validation = backtest_alpha_portfolio(
                    val_frames, val_scores, tickers=tickers,
                    engine=PortfolioEngine(**engine_params, **candidate),
                    initial_capital=INITIAL_CAPITAL,
                    reserve_exit_cost=True,
                )
            except ValueError as exc:
                log.warning("fold %s validation candidate %s: %s", fi, candidate, exc)
                continue
            objective = validation_score(validation)
            if objective is not None and (best_score is None or objective > best_score):
                best_score, allocation = objective, candidate

        meta_scores: dict[str, np.ndarray] | None = None
        if use_meta:
            meta = _meta_from_val(X[va][va_known], p_va[va_known], y_ret_primary[va][va_known],
                                  times[va][va_known].to_numpy())
            if meta is not None:
                df_te = pd.DataFrame({"p": p_te, "t": times[te].to_numpy()})
                med = df_te.groupby("t")["p"].transform("median")
                side_te = np.sign(df_te["p"].to_numpy() - med.to_numpy())
                side_te[side_te == 0] = 1.0
                proba = meta.predict_proba(X[te], side=side_te)[:, 1]
                _, meta_scores = _panel_frames_scores(panel.iloc[te], proba)

        try:
            bt = backtest_alpha_portfolio(
                frames, scores, tickers=tickers,
                engine=PortfolioEngine(**engine_params, **allocation, use_meta_size=meta_scores is not None),
                meta_scores=meta_scores,
                initial_capital=INITIAL_CAPITAL,
                include_equity_path=True,
                reserve_exit_cost=True,
            )
        except ValueError as exc:
            fold_rows.append({**row, "error": str(exc)})
            continue
        equity = np.asarray(bt["equity_path"])
        days = np.asarray(bt["equity_times"], dtype=np.int64) // 86400
        daily_paths.append(daily_equity_returns(equity, days, initial_capital=INITIAL_CAPITAL))
        if previous_test_end != fold["test_start"]:
            stitched_values.clear()
            stitched_days.clear()
        carry = max(0.0, stitched_values[-1][-1]) if stitched_values else INITIAL_CAPITAL
        stitched_values.append(equity * carry / INITIAL_CAPITAL)
        stitched_days.append(days)
        previous_test_end = fold["test_end"]
        fold_rows.append(
            {
                **row,
                "ret": bt["ret"],
                "sharpe": bt["sharpe"],
                "max_dd": bt["max_dd"],
                "n_days": bt["n_days"],
                "n_trades": bt["n_trades"],
                "fees_paid": bt["fees_paid"],
                "overnight_cost": bt["overnight_cost"],
                "estimated_exit_cost": bt["estimated_exit_cost"],
                "n_tickers": len(tickers),
                "use_meta": meta_scores is not None,
                "allocation": allocation,
                "allocation_validation_score": best_score,
            }
        )
        log.info(
            "fold=%s test=%s..%s ic=%.3f ret=%.3f sharpe=%.2f meta=%s trades=%s",
            fi, fold["test_start"].date(), fold["test_end"].date(), test_ic, bt["ret"],
            bt["sharpe"], meta_scores is not None, bt["n_trades"],
        )

    rets = [float(r["ret"]) for r in fold_rows if r.get("ret") is not None]
    sharpes = [float(r["sharpe"]) for r in fold_rows if r.get("sharpe") is not None]
    ics = [float(r["test_rank_ic"]) for r in fold_rows if r.get("sharpe") is not None]
    daily = np.concatenate(daily_paths) if daily_paths else np.empty(0)
    pooled_sharpe = sharpe_from_returns(daily) if daily.size >= 2 else None
    trailing_year = None
    if stitched_values and previous_test_end == folds[-1]["test_end"]:
        trailing_year = trailing_year_performance(
            np.concatenate(stitched_values), np.concatenate(stitched_days),
            initial_capital=INITIAL_CAPITAL,
        )
    return {
        "n_folds": len(fold_rows),
        "n_valid_folds": len(daily_paths),
        "n_oos_days": int(daily.size),
        "n_oos_trades": sum(int(row.get("n_trades", 0)) for row in fold_rows),
        "pooled_oos_sharpe": pooled_sharpe,
        "pooled_oos_ret": float(np.prod(1.0 + daily) - 1.0) if daily.size else None,
        "trailing_year": trailing_year,
        "protocol": {
            "version": "nested_label_end_v1",
            "model_fit": "past_observable_labels_only",
            "allocation_selection": "validation_net_sharpe_minus_twice_drawdown",
            "test_folds": "non_overlapping",
            "execution": "next_open_previous_completed_bar_liquidity",
            "terminal_cost": "reserved_on_final_open_positions",
            "sharpe_frequency": "daily",
            "sharpe_periods_per_year": 252,
            "risk_free_rate": 0.0,
        },
        "mean_ret": float(np.mean(rets)) if rets else None,
        "median_ret": float(np.median(rets)) if rets else None,
        "frac_positive": float(np.mean(np.array(rets) > 0)) if rets else None,
        "mean_sharpe": float(np.mean(sharpes)) if sharpes else None,
        "mean_test_rank_ic": float(np.mean(ics)) if ics else None,
        "criterion_sharpe_ge_1": bool(pooled_sharpe is not None and pooled_sharpe >= 1.0),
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
            "slippage": slippage,
            "overnight_borrow_rate": overnight_borrow_rate,
            "overnight_short_rate": overnight_short_rate,
            "step_months": step_months,
            "min_cs_score_std": min_cs_score_std,
            "max_w": max_w,
            "exclude_holdout_from": cutoff.isoformat() if cutoff is not None else None,
            "holdout_months": holdout_months,
            "tickers": tickers,
        },
    }
