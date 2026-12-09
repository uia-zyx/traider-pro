"""Tune portfolio rules on recorded out-of-sample scores and test one winner."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import islice, product
from pathlib import Path
from time import perf_counter
from typing import Any, Iterator

import numpy as np
import pandas as pd

from traider.backtest.alpha_e2e import (
    _build_scored_panel,
    _load_bundle,
    _panel_to_frames,
    _slice_panel,
)
from traider.data.holdout import holdout_cut_ts
from traider.portfolio.engine import PortfolioEngine, backtest_alpha_portfolio
from traider.portfolio.finrlx_pipeline import FinRLXConfig
from traider.research.frontier_bench import (
    FinRLXResearchEngine,
    _classic_scores,
    _meta_from_forward,
)
from traider.research.mom_residual import mom_residual_from_frames


EXECUTION = {
    "fee_rate": 0.0003,
    "slippage": 0.0001,
    "overnight_borrow_rate": 0.20,
    "overnight_short_rate": 0.10,
}
SIGNALS = ("alpha", "mom60", "sma", "donchian", "rsi")


@dataclass
class Trial:
    family: str
    signal: str
    params: dict[str, Any]
    tune_sharpe: float | None = None
    tune_ret: float | None = None
    tune_mdd: float | None = None
    tune_trades: int = 0
    elapsed_sec: float = 0.0
    error: str | None = None


def _load_tickers(data_dir: Path, n: int) -> list[str]:
    path = data_dir / "universe_liquid_runtime.json"
    if path.exists():
        tickers = json.loads(path.read_text(encoding="utf-8")).get("tickers")
        if tickers:
            return list(tickers)[:n]
    return ["SBER", "GAZP", "LKOH", "GMKN", "ROSN", "NVTK", "MTSS", "MAGN", "ALRS", "MOEX"][:n]


def _trial_grid() -> Iterator[Trial]:
    for signal in SIGNALS:
        for mode, reb, count, use_meta, threshold, max_w in product(
            ("topk", "z_sigma"), (40, 54, 80), (2, 3, 4), (False, True), (0.55, 0.65), (0.20, 0.30),
        ):
            if mode != "z_sigma" or count == 3:
                yield Trial(
                    f"engine_{mode}", signal,
                    dict(reb=reb, k=count, meta=use_meta, meta_th=threshold, max_w=max_w),
                )

        for alloc, reb, count, use_meta, threshold in product(
            ("z_sigma", "equal", "topk", "hrp"), (40, 54, 80), (3, 4), (False, True), (0.55, 0.65),
        ):
            yield Trial(
                f"finrlx_{alloc}", signal,
                dict(reb=reb, k=count, meta=use_meta, meta_th=threshold),
            )

        for reb, count, use_meta, threshold in product((40, 54, 80), (3, 4), (False, True), (0.55, 0.65)):
            yield Trial(
                "engine_finrlx", signal,
                dict(reb=reb, k=count, meta=use_meta, meta_th=threshold, max_w=0.20),
            )


def _simulate(
    trial: Trial,
    frames: dict[str, pd.DataFrame],
    scores: dict[str, np.ndarray],
    meta: dict[str, np.ndarray],
    *,
    cost_multiplier: float = 1.0,
) -> dict[str, Any]:
    params = trial.params
    execution = {key: value * cost_multiplier for key, value in EXECUTION.items()}
    if trial.family.startswith("finrlx_"):
        cfg = FinRLXConfig(
            topk_long=params["k"],
            topk_short=params["k"],
            alloc=trial.family.removeprefix("finrlx_"),
            use_meta=params["meta"],
            meta_enter_th=params["meta_th"],
            timing_floor=0.45,
            rvol_cap=2.5,
        )
        engine = FinRLXResearchEngine(cfg, rebalance_every=params["reb"], **execution)
    else:
        engine = PortfolioEngine(
            weight_mode=trial.family.removeprefix("engine_"),
            topk_long=params["k"],
            topk_short=params["k"],
            rebalance_every=params["reb"],
            use_meta_size=params["meta"],
            meta_enter_th=params["meta_th"],
            max_w=params["max_w"],
            ignore_regime=True,
            rank_mode=not params.get("fixed_rule", False),
            enter_th=0.65 if params.get("fixed_rule") else 0.40,
            exit_th=0.60 if params.get("fixed_rule") else 0.35,
            allow_short=True,
            leverage=1.0,
            **execution,
        )
    return backtest_alpha_portfolio(
        frames, scores, tickers=list(frames), engine=engine,
        meta_scores=meta if params["meta"] else None, reserve_exit_cost=True,
    )


def _rank_key(trial: Trial) -> tuple[bool, float, float, float]:
    if trial.tune_sharpe is None or trial.tune_ret is None or trial.tune_mdd is None:
        return (False, float("-inf"), float("-inf"), float("-inf"))
    return trial.tune_trades > 0, trial.tune_sharpe, trial.tune_mdd, trial.tune_ret


def _write_leaderboard(
    out: Path, trials: list[Trial], context: dict[str, Any], *, evaluated: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ranked = sorted(trials, key=_rank_key, reverse=True)
    family_winners: dict[str, dict[str, Any]] = {}
    for trial in ranked:
        if _rank_key(trial)[0]:
            family_winners.setdefault(trial.family, asdict(trial))
    all_trials = [asdict(trial) for trial in ranked]
    payload = {
        **context,
        "ok": evaluated is not None,
        "selection": "tune_only",
        "n_trials": len(trials),
        "champion": evaluated,
        "family_winners": family_winners,
        "top20": all_trials[:20],
        "trials": all_trials,
        "updated_at": pd.Timestamp.now("UTC").isoformat(),
    }
    path = out / "cycle_leaderboard.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return payload


def run_cycle(
    *,
    model_path: str | Path,
    data_dir: str | Path = "data",
    out_dir: str | Path = "logs/frontier_cycle",
    lookback_days: int = 900,
    holdout_months: int = 3,
    tune_months: int = 3,
    n_tickers: int = 10,
    max_trials: int | None = None,
) -> dict[str, Any]:
    from traider.backtest.alpha_e2e import _model_selection_boundary

    if tune_months <= 0 or holdout_months <= 0:
        raise ValueError("tune_months and holdout_months must be positive")
    if n_tickers < 2 or (max_trials is not None and max_trials < 1):
        raise ValueError("need at least two tickers and one trial")
    data_dir = Path(data_dir)
    model_path = Path(model_path)
    bundle = _load_bundle(model_path)
    boundary = _model_selection_boundary(bundle)
    if boundary is None:
        raise RuntimeError("model has no verified selection boundary; retrain it with the current alpha pipeline")

    tickers = _load_tickers(data_dir, n_tickers)
    panel = _build_scored_panel(
        model_path, data_dir, tickers, lookback_days=lookback_days, bundle=bundle,
    )
    cut = holdout_cut_ts(pd.DatetimeIndex(panel.index), holdout_months)
    if cut is None:
        raise RuntimeError("insufficient bars for holdout")
    tune_start = (cut - pd.DateOffset(months=tune_months)).normalize()
    if tune_start < boundary:
        raise RuntimeError("tune window overlaps model fit or selection; reserve both windows when training")

    eligible = _slice_panel(panel, boundary, None)
    tuning = _slice_panel(eligible, tune_start, cut)
    tickers = tuning["ticker"].drop_duplicates().tolist()
    if len(tickers) < 2:
        raise RuntimeError("need at least two tickers in the tune window")

    frames, alpha = _panel_to_frames(eligible[eligible["ticker"].isin(tickers)])
    all_scores = {
        "alpha": alpha,
        "mom60": mom_residual_from_frames(frames, tickers, win=60),
        **{signal: _classic_scores(frames, tickers, signal) for signal in ("sma", "donchian", "rsi")},
    }
    # Meta interprets sign(score - .5). Use centered, cross-sectional ranks for
    # alpha because its raw model score need not be a probability.
    ranked_alpha = eligible.loc[eligible["ticker"].isin(tickers), ["ticker", "score"]].copy()
    center = ranked_alpha.groupby(level=0)["score"].transform("median")
    ranked_alpha["score"] = 0.5 + 0.5 * np.sign(ranked_alpha["score"] - center)
    _, alpha_side = _panel_to_frames(ranked_alpha)
    all_meta = {
        signal: _meta_from_forward(frames, alpha_side if signal == "alpha" else scores, tickers)
        for signal, scores in all_scores.items()
    }

    def window(start: pd.Timestamp, end: pd.Timestamp | None):
        masks = {ticker: frame.index >= start for ticker, frame in frames.items()}
        if end is not None:
            masks = {ticker: mask & (frames[ticker].index < end) for ticker, mask in masks.items()}
        selected_frames = {ticker: frame.loc[masks[ticker]] for ticker, frame in frames.items()}
        return (
            selected_frames,
            {key: {ticker: val[ticker][masks[ticker]] for ticker in tickers} for key, val in all_scores.items()},
            {key: {ticker: val[ticker][masks[ticker]] for ticker in tickers} for key, val in all_meta.items()},
        )

    tune_frames, tune_scores, tune_meta = window(tune_start, cut)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    context = {
        "tickers": tickers,
        "model_path": str(model_path),
        "model_boundary": str(boundary),
        "tune_start": str(tune_start),
        "holdout_cut": str(cut),
        "holdout_end": str(pd.Timestamp(panel.index.max())),
        "execution": {
            **EXECUTION, "fill": "next_open", "liquidity": "previous_completed_bar",
            "reserve_exit_cost": True,
        },
        "stress_cost_multiplier": 2.0,
    }
    trials = []
    for trial in islice(_trial_grid(), max_trials):
        started = perf_counter()
        try:
            metrics = _simulate(trial, tune_frames, tune_scores[trial.signal], tune_meta[trial.signal])
            values = [float(metrics[name]) for name in ("sharpe", "ret", "max_dd")]
            if not np.all(np.isfinite(values)):
                raise ValueError("nonfinite tune metrics")
            trial.tune_sharpe, trial.tune_ret, trial.tune_mdd = values
            trial.tune_trades = int(metrics["n_trades"])
        except (ValueError, RuntimeError) as exc:
            trial.error = str(exc)
        trial.elapsed_sec = perf_counter() - started
        trials.append(trial)
        if len(trials) == 1 or len(trials) % 25 == 0:
            _write_leaderboard(out, trials, context)

    chosen = max(trials, key=_rank_key, default=None)
    if chosen is None or not _rank_key(chosen)[0]:
        _write_leaderboard(out, trials, context)
        raise RuntimeError("no tune trial produced an eligible trading strategy")

    hold_frames, hold_scores, hold_meta = window(cut, None)
    hold_args = (hold_frames, hold_scores[chosen.signal], hold_meta[chosen.signal])
    hold = _simulate(chosen, *hold_args)
    stress = _simulate(chosen, *hold_args, cost_multiplier=2.0)
    baseline = Trial(
        "engine_topk", "sma",
        dict(reb=54, k=2, meta=False, meta_th=0.55, max_w=0.25, fixed_rule=True),
    )
    baseline_result = _simulate(baseline, hold_frames, hold_scores["sma"], hold_meta["sma"])
    evaluated = {
        **asdict(chosen),
        "hold_sharpe": hold["sharpe"],
        "hold_ret": hold["ret"],
        "hold_mdd": hold["max_dd"],
        "hold_trades": hold["n_trades"],
        "hold_days": hold["n_days"],
        "hold_fees": hold["fees_paid"],
        "hold_overnight_cost": hold.get("overnight_cost", 0.0),
        "holdout_stress": {key: stress[key] for key in ("sharpe", "ret", "max_dd", "n_trades")},
        "holdout_sma_baseline": {key: baseline_result[key] for key in ("sharpe", "ret", "max_dd", "n_trades")},
    }
    return _write_leaderboard(out, trials, context, evaluated=evaluated)


if __name__ == "__main__":
    import sys

    from traider.cli import main

    main(["frontier-cycle", *sys.argv[1:]])
