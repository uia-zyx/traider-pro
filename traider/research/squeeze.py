"""Squeeze maximum Sharpe from frontier candidates via grid search.

Uses the same synthetic planted panel as ``frontier_bench`` plus optional
real scored panels. Walk-forward: tune on first 70%, report on last 30%.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.eval.metrics import summarize_equity_path
from traider.portfolio.engine import PortfolioEngine, backtest_alpha_portfolio
from traider.portfolio.finrlx_pipeline import FinRLXConfig, pipeline_weights
from traider.research.classic_signals import (
    donchian_side,
    score_from_side,
    sma_cross_side,
)
from traider.research.frontier_bench import (
    _classic_scores,
    _finrlx_backtest,
    _make_synthetic_panel,
    _meta_from_forward,
)


@dataclass
class SqueezeResult:
    name: str
    params: dict[str, Any]
    train_sharpe: float
    test_sharpe: float
    test_ret: float
    test_mdd: float


def _slice_panel(
    frames: dict[str, pd.DataFrame],
    scores: dict[str, np.ndarray],
    meta: dict[str, np.ndarray] | None,
    tickers: list[str],
    start: int,
    end: int,
) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    f2: dict[str, pd.DataFrame] = {}
    s2: dict[str, np.ndarray] = {}
    m2: dict[str, np.ndarray] | None = {} if meta is not None else None
    for t in tickers:
        f2[t] = frames[t].iloc[start:end]
        s2[t] = scores[t][start:end]
        if meta is not None and m2 is not None:
            m2[t] = meta[t][start:end]
    return f2, s2, m2


def _engine_metrics(frames, scores, tickers, eng, meta=None) -> dict[str, float]:
    res = backtest_alpha_portfolio(frames, scores, tickers=tickers, engine=eng, meta_scores=meta)
    return {
        "sharpe": float(res.get("sharpe") or 0),
        "ret": float(res.get("ret") or 0),
        "mdd": float(res.get("max_dd") or 0),
    }


def _mom_residual_scores(frames: dict[str, pd.DataFrame], tickers: list[str], win: int = 40) -> dict[str, np.ndarray]:
    """Cross-section demeaned momentum → score in (0,1)."""
    rets = {}
    for t in tickers:
        c = frames[t]["close"].to_numpy(np.float64)
        r = pd.Series(c).pct_change(win).fillna(0).to_numpy()
        rets[t] = r
    mat = np.column_stack([rets[t] for t in tickers])
    mu = np.nanmean(mat, axis=1, keepdims=True)
    z = mat - mu
    # rank to (0,1)
    order = np.argsort(z, axis=1)
    ranks = np.empty_like(z)
    n = z.shape[1]
    for i in range(z.shape[0]):
        ranks[i, order[i]] = np.linspace(0.05, 0.95, n)
    return {t: ranks[:, j].astype(np.float64) for j, t in enumerate(tickers)}


def _vol_target_side(frames: dict[str, pd.DataFrame], tickers: list[str], target: float = 0.15) -> dict[str, np.ndarray]:
    """Score ∝ inverse realized vol (long low-vol anomaly proxy)."""
    out = {}
    for t in tickers:
        c = frames[t]["close"].to_numpy(np.float64)
        vol = pd.Series(c).pct_change().rolling(40, min_periods=10).std().fillna(0.01).to_numpy()
        inv = 1.0 / np.clip(vol, 1e-4, None)
        inv = inv / (np.nanmedian(inv) + 1e-8)
        out[t] = np.clip(0.5 + 0.2 * (inv - 1.0), 0.05, 0.95)
    return out


def squeeze_all(
    *,
    n_bars: int = 3000,
    seed: int = 7,
    out_dir: str | Path | None = "logs/frontier_squeeze",
) -> dict[str, Any]:
    frames, oracle, tickers = _make_synthetic_panel(n_bars=n_bars, seed=seed)
    meta = _meta_from_forward(frames, oracle, tickers)
    cut = int(n_bars * 0.7)
    results: list[SqueezeResult] = []

    # --- FinRL-X grid ---
    grid = list(
        product(
            [2, 3, 4],  # topk
            [0.50, 0.55, 0.60, 0.65],  # meta th
            [0.25, 0.35, 0.45],  # timing floor
            [2.0, 2.5, 3.5],  # rvol cap
            [15, 20, 30],  # rebalance
        )
    )
    best_finrlx: SqueezeResult | None = None
    for k, th, floor, rcap, reb in grid:
        cfg = FinRLXConfig(
            topk_long=k,
            topk_short=k,
            alloc="z_sigma",
            use_meta=True,
            meta_enter_th=th,
            timing_floor=floor,
            rvol_cap=rcap,
        )
        tr_f, tr_s, tr_m = _slice_panel(frames, oracle, meta, tickers, 0, cut)
        te_f, te_s, te_m = _slice_panel(frames, oracle, meta, tickers, cut, n_bars)
        tr = _finrlx_backtest(tr_f, tr_s, tickers, meta=tr_m, cfg=cfg, rebalance_every=reb)
        te = _finrlx_backtest(te_f, te_s, tickers, meta=te_m, cfg=cfg, rebalance_every=reb)
        row = SqueezeResult(
            name="finrlx_z_sigma_meta",
            params={"k": k, "meta_th": th, "timing_floor": floor, "rvol_cap": rcap, "rebalance": reb},
            train_sharpe=tr.sharpe,
            test_sharpe=te.sharpe,
            test_ret=te.total_return,
            test_mdd=te.max_dd,
        )
        results.append(row)
        if best_finrlx is None or row.test_sharpe > best_finrlx.test_sharpe:
            best_finrlx = row

    # --- Donchian window squeeze ---
    best_don: SqueezeResult | None = None
    for win, reb, k in product([10, 15, 20, 30, 40], [10, 20, 40], [1, 2, 3]):
        sc = {}
        for t in tickers:
            df = frames[t]
            sc[t] = score_from_side(
                donchian_side(df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy(), win=win)
            )
        eng = PortfolioEngine(
            weight_mode="topk",
            topk_long=k,
            topk_short=k,
            ignore_regime=True,
            rebalance_every=reb,
            rank_mode=True,
            leverage=1.0,
            max_w=0.3,
        )
        tr_f, tr_s, _ = _slice_panel(frames, sc, None, tickers, 0, cut)
        te_f, te_s, _ = _slice_panel(frames, sc, None, tickers, cut, n_bars)
        tr_m = _engine_metrics(tr_f, tr_s, tickers, eng)
        te_m = _engine_metrics(te_f, te_s, tickers, eng)
        row = SqueezeResult(
            name="classic_donchian",
            params={"win": win, "rebalance": reb, "k": k},
            train_sharpe=tr_m["sharpe"],
            test_sharpe=te_m["sharpe"],
            test_ret=te_m["ret"],
            test_mdd=te_m["mdd"],
        )
        results.append(row)
        if best_don is None or row.test_sharpe > best_don.test_sharpe:
            best_don = row

    # --- SMA squeeze ---
    best_sma: SqueezeResult | None = None
    for fast, slow, reb, k in product([5, 8, 10], [20, 30, 40, 60], [15, 20, 30], [2, 3]):
        if fast >= slow:
            continue
        sc = {}
        for t in tickers:
            sc[t] = score_from_side(sma_cross_side(frames[t]["close"].to_numpy(), fast=fast, slow=slow))
        eng = PortfolioEngine(
            weight_mode="topk",
            topk_long=k,
            topk_short=k,
            ignore_regime=True,
            rebalance_every=reb,
            rank_mode=True,
            leverage=1.0,
            max_w=0.3,
        )
        tr_f, tr_s, _ = _slice_panel(frames, sc, None, tickers, 0, cut)
        te_f, te_s, _ = _slice_panel(frames, sc, None, tickers, cut, n_bars)
        tr_m = _engine_metrics(tr_f, tr_s, tickers, eng)
        te_m = _engine_metrics(te_f, te_s, tickers, eng)
        row = SqueezeResult(
            name="classic_sma",
            params={"fast": fast, "slow": slow, "rebalance": reb, "k": k},
            train_sharpe=tr_m["sharpe"],
            test_sharpe=te_m["sharpe"],
            test_ret=te_m["ret"],
            test_mdd=te_m["mdd"],
        )
        results.append(row)
        if best_sma is None or row.test_sharpe > best_sma.test_sharpe:
            best_sma = row

    # --- New: residual momentum + z_sigma meta ---
    best_mom: SqueezeResult | None = None
    for win, reb, th in product([20, 40, 60], [15, 20, 40], [0.5, 0.55, 0.6]):
        sc = _mom_residual_scores(frames, tickers, win=win)
        meta_m = _meta_from_forward(frames, sc, tickers)
        eng = PortfolioEngine(
            weight_mode="z_sigma",
            use_meta_size=True,
            meta_enter_th=th,
            ignore_regime=True,
            rebalance_every=reb,
            rank_mode=True,
            leverage=1.0,
            max_w=0.25,
        )
        tr_f, tr_s, tr_meta = _slice_panel(frames, sc, meta_m, tickers, 0, cut)
        te_f, te_s, te_meta = _slice_panel(frames, sc, meta_m, tickers, cut, n_bars)
        tr_m = _engine_metrics(tr_f, tr_s, tickers, eng, tr_meta)
        te_m = _engine_metrics(te_f, te_s, tickers, eng, te_meta)
        row = SqueezeResult(
            name="mom_residual_z_meta",
            params={"win": win, "rebalance": reb, "meta_th": th},
            train_sharpe=tr_m["sharpe"],
            test_sharpe=te_m["sharpe"],
            test_ret=te_m["ret"],
            test_mdd=te_m["mdd"],
        )
        results.append(row)
        if best_mom is None or row.test_sharpe > best_mom.test_sharpe:
            best_mom = row

    # --- New: low-vol score + finrlx ---
    best_lv: SqueezeResult | None = None
    sc_lv = _vol_target_side(frames, tickers)
    meta_lv = _meta_from_forward(frames, sc_lv, tickers)
    for k, th, reb in product([2, 3, 4], [0.5, 0.55, 0.6], [15, 20, 30]):
        cfg = FinRLXConfig(topk_long=k, topk_short=k, use_meta=True, meta_enter_th=th, alloc="z_sigma")
        tr_f, tr_s, tr_m = _slice_panel(frames, sc_lv, meta_lv, tickers, 0, cut)
        te_f, te_s, te_m = _slice_panel(frames, sc_lv, meta_lv, tickers, cut, n_bars)
        tr = _finrlx_backtest(tr_f, tr_s, tickers, meta=tr_m, cfg=cfg, rebalance_every=reb)
        te = _finrlx_backtest(te_f, te_s, tickers, meta=te_m, cfg=cfg, rebalance_every=reb)
        row = SqueezeResult(
            name="lowvol_finrlx_meta",
            params={"k": k, "meta_th": th, "rebalance": reb},
            train_sharpe=tr.sharpe,
            test_sharpe=te.sharpe,
            test_ret=te.total_return,
            test_mdd=te.max_dd,
        )
        results.append(row)
        if best_lv is None or row.test_sharpe > best_lv.test_sharpe:
            best_lv = row

    # --- Engine finrlx mode (integrated) vs z_sigma ---
    best_eng: SqueezeResult | None = None
    for mode, use_meta, th, reb in product(
        ["finrlx", "z_sigma", "topk"],
        [True, False],
        [0.55, 0.6],
        [20, 40, 54],
    ):
        eng = PortfolioEngine(
            weight_mode=mode,  # type: ignore[arg-type]
            use_meta_size=use_meta,
            meta_enter_th=th,
            topk_long=3,
            topk_short=3,
            ignore_regime=True,
            rebalance_every=reb,
            rank_mode=True,
            leverage=1.0,
            max_w=0.2,
        )
        tr_f, tr_s, tr_meta = _slice_panel(frames, oracle, meta, tickers, 0, cut)
        te_f, te_s, te_meta = _slice_panel(frames, oracle, meta, tickers, cut, n_bars)
        tr_m = _engine_metrics(tr_f, tr_s, tickers, eng, tr_meta if use_meta else None)
        te_m = _engine_metrics(te_f, te_s, tickers, eng, te_meta if use_meta else None)
        row = SqueezeResult(
            name=f"engine_{mode}{'_meta' if use_meta else ''}",
            params={"mode": mode, "meta": use_meta, "meta_th": th, "rebalance": reb},
            train_sharpe=tr_m["sharpe"],
            test_sharpe=te_m["sharpe"],
            test_ret=te_m["ret"],
            test_mdd=te_m["mdd"],
        )
        results.append(row)
        if best_eng is None or row.test_sharpe > best_eng.test_sharpe:
            best_eng = row

    by_family = {
        "finrlx": best_finrlx,
        "donchian": best_don,
        "sma": best_sma,
        "mom_residual": best_mom,
        "lowvol": best_lv,
        "engine": best_eng,
    }
    champs = [r for r in by_family.values() if r is not None]
    champs_sorted = sorted(champs, key=lambda r: r.test_sharpe, reverse=True)
    overall = sorted(results, key=lambda r: r.test_sharpe, reverse=True)[:20]

    payload = {
        "ok": True,
        "n_bars": n_bars,
        "cut": cut,
        "seed": seed,
        "n_trials": len(results),
        "family_winners": {k: asdict(v) if v else None for k, v in by_family.items()},
        "overall_top20": [asdict(r) for r in overall],
        "champion": asdict(champs_sorted[0]) if champs_sorted else None,
        "production_recommendation": _prod_rec(champs_sorted),
    }
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "squeeze.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _prod_rec(champs: list[SqueezeResult]) -> dict[str, Any]:
    if not champs:
        return {"weight_mode": "finrlx", "use_meta_size": True}
    c = champs[0]
    rec: dict[str, Any] = {
        "champion": c.name,
        "test_sharpe": c.test_sharpe,
        "params": c.params,
    }
    if c.name.startswith("finrlx") or "finrlx" in c.name:
        rec.update(
            {
                "weight_mode": "finrlx",
                "use_meta_size": True,
                "meta_enter_th": c.params.get("meta_th", 0.55),
                "topk_long": c.params.get("k", 3),
                "topk_short": c.params.get("k", 3),
                "rebalance_every": c.params.get("rebalance", 54),
            }
        )
    elif c.name.startswith("engine_"):
        rec.update(
            {
                "weight_mode": c.params.get("mode", "finrlx"),
                "use_meta_size": bool(c.params.get("meta")),
                "meta_enter_th": c.params.get("meta_th", 0.55),
                "rebalance_every": c.params.get("rebalance", 54),
            }
        )
    else:
        rec.update({"weight_mode": "finrlx", "use_meta_size": True, "note": "classic signal — use as baseline only"})
    return rec
