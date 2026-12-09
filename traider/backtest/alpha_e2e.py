"""End-to-end alpha evaluation with separate validation and final test windows."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.alpha.panel_v4 import build_or_load_ticker_features
from traider.backtest.selection import validation_score
from traider.data.holdout import holdout_cut_ts
from traider.eval.metrics import trailing_year_performance
from traider.features.v4 import add_cross_sectional_ranks
from traider.logutil import get_logger, set_run_context
from traider.portfolio.engine import PortfolioEngine, backtest_alpha_portfolio

log = get_logger("traider.backtest.alpha_e2e")


def _load_bundle(path: Path) -> dict[str, Any]:
    import joblib

    return joblib.load(path)


def _predict_bundle(bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Score rows for classifier (proba) or rank/regression (raw score) bundles."""
    backend = str(bundle.get("backend", "lightgbm"))
    model = bundle["model"]
    # Rank / regression backends emit continuous scores (not class probabilities).
    if backend in {"lightgbm", "sklearn_reg", "numpy_reg"} or not hasattr(
        model, "predict_proba"
    ):
        p = np.asarray(model.predict(X), dtype=np.float64)
    else:
        p = np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)
    cal = bundle.get("calibrator")
    if cal is not None:
        p = np.asarray(cal.predict(p), dtype=np.float64)
    return p


def _panel_to_frames(
    panel: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray]]:
    frames: dict[str, pd.DataFrame] = {}
    scores: dict[str, np.ndarray] = {}
    for t, g in panel.groupby("ticker", sort=False):
        frames[str(t)] = g.drop(columns=["ticker", "score"], errors="ignore")
        scores[str(t)] = g["score"].to_numpy(np.float64)
    return frames, scores


def _build_scored_panel(
    model_path: Path,
    data_dir: Path,
    tickers: list[str],
    *,
    lookback_days: int,
    bundle: dict[str, Any] | None = None,
    require_all: bool = False,
) -> pd.DataFrame:
    if bundle is None:
        bundle = _load_bundle(model_path)
    feat_cols = list(bundle.get("feat_cols") or [])
    if not feat_cols:
        raise RuntimeError("model bundle missing feat_cols")

    chunks: list[pd.DataFrame] = []
    missing: list[str] = []
    for t in dict.fromkeys(tickers):
        try:
            df = build_or_load_ticker_features(t, data_dir, lookback_days=lookback_days)
        except Exception as e:
            log.warning("skip %s: %s", t, e)
            missing.append(t)
            continue
        if df.empty:
            missing.append(t)
            continue
        part = df.copy()
        part["ticker"] = t
        chunks.append(part)
    if require_all and missing:
        raise RuntimeError(f"missing features for selected tickers: {', '.join(missing)}")
    if len(chunks) < 2:
        raise RuntimeError("need >=2 tickers with features for e2e")

    panel = pd.concat(chunks, axis=0).sort_index()
    panel = add_cross_sectional_ranks(panel)
    missing = [c for c in feat_cols if c not in panel.columns]
    if missing:
        raise RuntimeError(f"panel missing feat cols: {missing[:8]}")

    X = panel[feat_cols].to_numpy(np.float32)
    panel = panel.copy()
    panel["score"] = _predict_bundle(bundle, X)
    return panel


def _slice_panel(
    panel: pd.DataFrame, start: pd.Timestamp | None, end: pd.Timestamp | None
) -> pd.DataFrame:
    out = panel
    if start is not None:
        out = out.loc[out.index >= start]
    if end is not None:
        out = out.loc[out.index < end]
    return out


def _model_selection_boundary(bundle: dict[str, Any]) -> pd.Timestamp | None:
    meta = bundle.get("meta") or {}
    if meta.get("validation_protocol") != "expanding_label_end_v1" or not meta.get("train_label_end"):
        return None
    train_end = pd.Timestamp(meta["train_label_end"])
    holdout_cut = meta.get("holdout_cut")
    return max(pd.Timestamp(holdout_cut), train_end + pd.Timedelta(nanoseconds=1)) if holdout_cut else (
        train_end + pd.Timedelta(nanoseconds=1)
    )


def run_alpha_e2e_holdout(
    model_path: str | Path,
    data_dir: str | Path,
    tickers: list[str],
    *,
    lookback_days: int = 900,
    holdout_months: int = 6,
    out_dir: str | Path | None = None,
    allow_short: bool = False,
    leverage: float = 1.0,
    engine_kwargs: dict[str, Any] | None = None,
    sweep: bool = False,
    tune_months: int = 3,
) -> dict[str, Any]:
    set_run_context("alpha_e2e", stage="holdout_backtest")
    data_dir = Path(data_dir)
    model_path = Path(model_path)
    bundle = _load_bundle(model_path)
    panel = _build_scored_panel(
        model_path, data_dir, tickers, lookback_days=lookback_days, bundle=bundle,
        require_all=True,
    )
    cut = holdout_cut_ts(pd.DatetimeIndex(panel.index), holdout_months)
    if cut is None and holdout_months > 0:
        raise RuntimeError("not enough market history for the requested portfolio holdout")
    model_oos_from = _model_selection_boundary(bundle)
    if cut is not None and model_oos_from is not None:
        cut = max(cut, model_oos_from)
        scope = "model_out_of_sample"
    elif cut is not None:
        scope = "unverified_legacy"
    else:
        scope = "full_history"

    hold_panel = _slice_panel(panel, cut, None)
    if hold_panel.empty:
        raise RuntimeError("holdout panel empty after applying model training boundary")
    missing_holdout = sorted(set(tickers) - set(hold_panel["ticker"]))
    if missing_holdout:
        raise RuntimeError(f"selected tickers have no holdout data: {', '.join(missing_holdout)}")
    kw = dict(engine_kwargs or {})
    kw.setdefault("allow_short", allow_short)
    kw.setdefault("leverage", float(leverage))
    tune_panel = None
    if sweep:
        if cut is None or model_oos_from is None:
            raise RuntimeError("portfolio sweep requires a verified alpha model and separate holdout")
        if tune_months < 1:
            raise ValueError("tune_months must be positive")
        tune_start = max(cut - pd.DateOffset(months=tune_months), model_oos_from)
        tune_panel = _slice_panel(panel, tune_start, cut)
        if tune_panel.empty or tune_panel.index.normalize().nunique() < 15:
            raise RuntimeError(
                "no separate out-of-sample tuning window; shorten the final holdout "
                "or train with a longer reserved holdout"
            )
        missing_tune = sorted(set(tickers) - set(tune_panel["ticker"]))
        if missing_tune:
            raise RuntimeError(f"selected tickers have no tune data: {', '.join(missing_tune)}")

    sims_root = Path(os.environ.get("LOG_DIR", "logs/traider")).parent / "sims"
    stamp = pd.Timestamp.utcnow().strftime("%Y%m%dT%H%M%S%fZ")
    out = Path(out_dir) if out_dir else (sims_root / f"sim_{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    tune_metrics: dict[str, Any] = {}
    if tune_panel is not None:
        kw = _sweep_configs(tune_panel, engine_kwargs=kw, out=out)
        tune_metrics = {
            "sweep_cfg": kw,
            "tune_window": {"start": tune_start.isoformat(), "end_exclusive": cut.isoformat(),
                            "rows": len(tune_panel)},
        }

    eng = PortfolioEngine(**kw)
    frames, scores = _panel_to_frames(hold_panel)
    if len(frames) < 2:
        raise RuntimeError("holdout requires at least two tickers")
    metrics = backtest_alpha_portfolio(
        frames, scores, tickers=list(frames), engine=eng, out_dir=out, reserve_exit_cost=True,
        include_equity_path=True,
    )
    equity, times = np.asarray(metrics.pop("equity_path")), np.asarray(metrics.pop("equity_times"))
    training_names = (bundle.get("meta") or {}).get("tickers") or []
    metrics.update(
        **tune_metrics,
        evaluation_scope=scope,
        model_oos_from=model_oos_from.isoformat() if model_oos_from is not None else None,
        holdout_first_bar=pd.Timestamp(times[0], unit="s").isoformat(),
        holdout_last_bar=pd.Timestamp(times[-1], unit="s").isoformat(),
        universe_matches_training=bool(training_names) and set(training_names) == set(frames),
        trailing_year=trailing_year_performance(equity, times // 86400, initial_capital=float(equity[0])),
    )
    return _finalize(metrics, out, model_path, cut, allow_short=eng.allow_short)


def _finalize(
    metrics: dict[str, Any],
    out: Path,
    model_path: Path,
    cut: Any,
    *,
    allow_short: bool,
) -> dict[str, Any]:
    eq_path = out / "equity.parquet"
    metrics["model_path"] = str(model_path)
    metrics["holdout_cut"] = str(cut) if cut is not None else None
    metrics["allow_short"] = allow_short
    metrics["n_tickers"] = len(metrics.get("tickers") or [])
    metrics["run_dir"] = str(out)
    metrics["run_id"] = out.name
    metrics["created_at"] = pd.Timestamp.utcnow().isoformat()
    (out / "e2e_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # Mirror latest into classic path for convenience
    latest = out.parent.parent / "backtest_alpha_holdout"
    if out.parent.name == "sims":
        latest.mkdir(parents=True, exist_ok=True)
        (latest / "e2e_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if eq_path.exists():
            import shutil

            shutil.copy2(eq_path, latest / "equity.parquet")
            if (out / "trades.parquet").exists():
                shutil.copy2(out / "trades.parquet", latest / "trades.parquet")
    log.info(
        "e2e ret=%.3f sharpe=%.2f mdd=%.3f trades=%s scope=%s run=%s",
        metrics.get("ret", 0),
        metrics.get("sharpe", 0),
        metrics.get("max_dd", 0),
        metrics.get("n_trades", 0),
        metrics["evaluation_scope"],
        out.name,
    )
    return metrics


def _sweep_configs(
    tune_panel: pd.DataFrame, *, engine_kwargs: dict[str, Any], out: Path
) -> dict[str, Any]:
    frames, scores = _panel_to_frames(tune_panel)
    base = PortfolioEngine(**engine_kwargs)
    candidates = []
    for bars in (base.rebalance_every, 2 * base.rebalance_every):
        for eps in dict.fromkeys((base.weight_eps, base.weight_eps / 2)):
            config = {**engine_kwargs, "rebalance_every": bars, "weight_eps": eps}
            candidates.append(config)
            if base.weight_mode == "topk" and base.rank_mode:
                candidates.append({**config, "min_cs_pct": min(0.99, base.min_cs_pct + 0.1)})

    rows = []
    best_cfg = None
    best_score = None
    for cfg in candidates:
        try:
            result = backtest_alpha_portfolio(
                frames, scores, tickers=list(frames), engine=PortfolioEngine(**cfg),
                reserve_exit_cost=True,
            )
        except ValueError as exc:
            rows.append({"config": cfg, "error": str(exc)})
            continue
        score = validation_score(result)
        rows.append({
            "config": cfg,
            **{name: result[name] for name in ("ret", "sharpe", "max_dd", "n_trades", "n_days")},
            "score": score,
        })
        if score is not None and (best_score is None or score > best_score):
            best_score, best_cfg = score, cfg

    (out / "sweep_tune_results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if best_cfg is None:
        raise RuntimeError("no portfolio candidate met the validation activity and drawdown criteria")
    log.info("tune_best score=%.3f cfg=%s", best_score, best_cfg)
    return best_cfg
