"""Synthetic allocator grid search with a separate final evaluation slice."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import partial
from itertools import product
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from traider.portfolio.engine import PortfolioEngine, backtest_alpha_portfolio
from traider.portfolio.finrlx_pipeline import FinRLXConfig
from traider.research.classic_signals import donchian_side, score_from_side, sma_cross_side
from traider.research.frontier_bench import (
    FinRLXResearchEngine,
    _make_synthetic_panel,
    _meta_from_forward,
)
from traider.research.mom_residual import mom_residual_from_frames


@dataclass
class SqueezeResult:
    name: str
    params: dict[str, Any]
    train_sharpe: float
    train_trades: int
    test_sharpe: float | None = None
    test_ret: float | None = None
    test_mdd: float | None = None


def _vol_target_scores(frames: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    """Score each symbol against its own trailing realized volatility."""
    out = {}
    for ticker, frame in frames.items():
        returns = frame["close"].pct_change(fill_method=None)
        vol = returns.rolling(40, min_periods=10).std().clip(lower=1e-4)
        typical = vol.rolling(120, min_periods=20).median()
        out[ticker] = (0.5 + 0.2 * (typical / vol - 1.0)).clip(0.05, 0.95).fillna(0.5).to_numpy()
    return out


def _engine(
    mode: str, *, k: int, reb: int, max_w: float, use_meta: bool = False, threshold: float = 0.55,
) -> PortfolioEngine:
    return PortfolioEngine(
        weight_mode=mode,
        topk_long=k,
        topk_short=k,
        ignore_regime=True,
        rebalance_every=reb,
        rank_mode=True,
        leverage=1.0,
        max_w=max_w,
        use_meta_size=use_meta,
        meta_enter_th=threshold,
    )


def squeeze_all(
    *,
    n_bars: int = 3000,
    seed: int = 7,
    out_dir: str | Path | None = "logs/frontier_squeeze",
) -> dict[str, Any]:
    frames, planted, tickers = _make_synthetic_panel(n_bars=n_bars, seed=seed)
    meta = _meta_from_forward(frames, planted, tickers)
    cut = int(n_bars * 0.7)
    if n_bars - cut < 10:
        raise ValueError("the final slice needs at least 10 bars")
    results: list[SqueezeResult] = []
    best: SqueezeResult | None = None
    evaluate_best: Callable[[], dict[str, Any]] | None = None

    def consider(
        name: str,
        params: dict[str, Any],
        scores: dict[str, np.ndarray],
        meta_scores: dict[str, np.ndarray] | None,
        build_engine: Callable[[], PortfolioEngine],
    ) -> None:
        nonlocal best, evaluate_best

        def evaluate(start: int, end: int) -> dict[str, Any]:
            return backtest_alpha_portfolio(
                {ticker: frame.iloc[start:end] for ticker, frame in frames.items()},
                {ticker: score[start:end] for ticker, score in scores.items()},
                tickers=tickers,
                engine=build_engine(),
                meta_scores=None if meta_scores is None else {
                    ticker: score[start:end] for ticker, score in meta_scores.items()
                },
            )

        tune = evaluate(0, cut)
        result = SqueezeResult(name, params, float(tune["sharpe"]), int(tune["n_trades"]))
        results.append(result)
        if result.train_trades and (best is None or result.train_sharpe > best.train_sharpe):
            best = result
            evaluate_best = partial(evaluate, cut, n_bars)

    for k, threshold, floor, rvol_cap, reb in product(
        (2, 3, 4), (0.50, 0.55, 0.60, 0.65), (0.25, 0.35, 0.45), (2.0, 2.5, 3.5), (15, 20, 30),
    ):
        cfg = FinRLXConfig(
            topk_long=k, topk_short=k, alloc="z_sigma", use_meta=True,
            meta_enter_th=threshold, timing_floor=floor, rvol_cap=rvol_cap,
        )
        consider(
            "finrlx_z_sigma_meta",
            dict(k=k, meta_th=threshold, timing_floor=floor, rvol_cap=rvol_cap, rebalance=reb),
            planted, meta, partial(FinRLXResearchEngine, cfg, rebalance_every=reb),
        )

    for win in (10, 15, 20, 30, 40):
        scores = {
            ticker: score_from_side(donchian_side(
                frame["high"].to_numpy(), frame["low"].to_numpy(), frame["close"].to_numpy(), win=win,
            ))
            for ticker, frame in frames.items()
        }
        for reb, k in product((10, 20, 40), (1, 2, 3)):
            consider(
                "classic_donchian", dict(win=win, rebalance=reb, k=k), scores, None,
                partial(_engine, "topk", k=k, reb=reb, max_w=0.30),
            )

    for fast, slow in product((5, 8, 10), (20, 30, 40, 60)):
        scores = {
            ticker: score_from_side(sma_cross_side(frame["close"].to_numpy(), fast=fast, slow=slow))
            for ticker, frame in frames.items()
        }
        for reb, k in product((15, 20, 30), (2, 3)):
            consider(
                "classic_sma", dict(fast=fast, slow=slow, rebalance=reb, k=k), scores, None,
                partial(_engine, "topk", k=k, reb=reb, max_w=0.30),
            )

    for win in (20, 40, 60):
        scores = mom_residual_from_frames(frames, tickers, win=win)
        mom_meta = _meta_from_forward(frames, scores, tickers)
        for reb, threshold in product((15, 20, 40), (0.50, 0.55, 0.60)):
            consider(
                "mom_residual_z_meta", dict(win=win, rebalance=reb, meta_th=threshold), scores, mom_meta,
                partial(_engine, "z_sigma", k=2, reb=reb, max_w=0.25, use_meta=True, threshold=threshold),
            )

    low_vol = _vol_target_scores(frames)
    low_vol_meta = _meta_from_forward(frames, low_vol, tickers)
    for k, threshold, reb in product((2, 3, 4), (0.50, 0.55, 0.60), (15, 20, 30)):
        cfg = FinRLXConfig(topk_long=k, topk_short=k, use_meta=True, meta_enter_th=threshold, alloc="z_sigma")
        consider(
            "lowvol_finrlx_meta", dict(k=k, meta_th=threshold, rebalance=reb), low_vol, low_vol_meta,
            partial(FinRLXResearchEngine, cfg, rebalance_every=reb),
        )

    for mode, use_meta, threshold, reb in product(
        ("finrlx", "z_sigma", "topk"), (True, False), (0.55, 0.60), (20, 40, 54),
    ):
        consider(
            f"engine_{mode}{'_meta' if use_meta else ''}",
            dict(mode=mode, meta=use_meta, meta_th=threshold, rebalance=reb),
            planted, meta if use_meta else None,
            partial(_engine, mode, k=3, reb=reb, max_w=0.2, use_meta=use_meta, threshold=threshold),
        )

    if best is not None and evaluate_best is not None:
        test = evaluate_best()
        best.test_sharpe = float(test["sharpe"])
        best.test_ret = float(test["ret"])
        best.test_mdd = float(test["max_dd"])

    ranked = sorted(results, key=lambda row: (row.train_trades > 0, row.train_sharpe), reverse=True)
    family_winners: dict[str, dict[str, Any]] = {}
    for row in ranked:
        if row.train_trades:
            family_winners.setdefault(row.name, asdict(row))
    payload = {
        "ok": best is not None,
        "evidence": "synthetic_smoke",
        "selection": "tune_only",
        "n_bars": n_bars,
        "cut": cut,
        "seed": seed,
        "n_trials": len(results),
        "family_winners": family_winners,
        "overall_top20": [asdict(row) for row in ranked[:20]],
        "champion": asdict(best) if best is not None else None,
        "production_recommendation": {"deployable": False, "evidence": "synthetic_smoke"},
    }
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "squeeze.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
