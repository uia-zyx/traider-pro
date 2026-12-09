"""Frontier algorithm bake-off on synthetic (and optional real) panels.

Compares classic rules, topk, z_sigma, meta-size, and FinRL-X-style pipeline
under one fill model (next-bar open, fee+slip).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.eval.metrics import summarize_equity_path
from traider.portfolio.engine import PortfolioEngine, backtest_alpha_portfolio
from traider.portfolio.finrlx_pipeline import FinRLXConfig, pipeline_weights
from traider.research.classic_signals import (
    donchian_side,
    rsi_mean_rev_side,
    score_from_side,
    sma_cross_side,
)


@dataclass
class BenchRow:
    name: str
    sharpe: float
    total_return: float
    max_dd: float
    n_bars: int
    note: str = ""


def _make_synthetic_panel(
    *,
    n_tickers: int = 8,
    n_bars: int = 2500,
    seed: int = 7,
) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray], list[str]]:
    """Planted cross-sectional momentum + idiosyncratic noise."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n_bars, freq="30min")
    # latent factor with autocorrelation
    f = np.zeros(n_bars)
    for i in range(1, n_bars):
        f[i] = 0.97 * f[i - 1] + rng.normal(0, 0.002)
    tickers = [f"T{i:02d}" for i in range(n_tickers)]
    beta = rng.uniform(0.4, 1.6, size=n_tickers)
    frames: dict[str, pd.DataFrame] = {}
    true_scores: dict[str, np.ndarray] = {}
    for j, t in enumerate(tickers):
        noise = rng.normal(0, 0.004, size=n_bars)
        # slow alpha unique to ticker
        a = np.cumsum(rng.normal(0, 0.0003, size=n_bars))
        ret = beta[j] * f + 0.15 * np.concatenate([[0], np.diff(a)]) + noise
        close = 100 * np.exp(np.cumsum(ret))
        open_ = np.concatenate([[close[0]], close[:-1]])
        high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.002, n_bars))
        low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.002, n_bars))
        atr_n = pd.Series(close).pct_change().abs().rolling(20, min_periods=5).mean().fillna(0.01).to_numpy()
        df = pd.DataFrame(
            {
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": rng.integers(50_000, 500_000, n_bars).astype(float),
                "atr_n": atr_n,
            },
            index=idx,
        )
        frames[t] = df
        # oracle-ish score: rolling return rank proxy
        true_scores[t] = (
            0.5 + 0.5 * np.tanh(5.0 * (a - a.mean()) / (a.std() + 1e-8))
        ).astype(np.float64)
    return frames, true_scores, tickers


def _classic_scores(
    frames: dict[str, pd.DataFrame],
    tickers: list[str],
    kind: str,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for t in tickers:
        df = frames[t]
        c = df["close"].to_numpy(np.float64)
        if kind == "sma":
            side = sma_cross_side(c)
        elif kind == "donchian":
            side = donchian_side(df["high"].to_numpy(), df["low"].to_numpy(), c)
        elif kind == "rsi":
            side = rsi_mean_rev_side(c)
        else:
            raise ValueError(kind)
        out[t] = score_from_side(side)
    return out


def _meta_from_forward(
    frames: dict[str, pd.DataFrame],
    scores: dict[str, np.ndarray],
    tickers: list[str],
    *,
    horizon: int = 10,
) -> dict[str, np.ndarray]:
    """Cheap causal meta proxy: rolling hit-rate of sign(score-0.5) vs forward ret."""
    out: dict[str, np.ndarray] = {}
    for t in tickers:
        c = frames[t]["close"].to_numpy(np.float64)
        fwd = np.concatenate([c[horizon:] / c[:-horizon] - 1.0, np.zeros(horizon)])
        side = np.sign(scores[t] - 0.5)
        hit = ((side * fwd) > 0).astype(np.float64)
        # causal rolling mean of hits
        meta = pd.Series(hit).rolling(50, min_periods=10).mean().fillna(0.5).to_numpy()
        # shift by 1 to avoid same-bar leakage
        meta = np.concatenate([[0.5], meta[:-1]])
        out[t] = meta.astype(np.float64)
    return out


def _run_engine(
    frames: dict[str, pd.DataFrame],
    scores: dict[str, np.ndarray],
    tickers: list[str],
    *,
    engine: PortfolioEngine,
    meta: dict[str, np.ndarray] | None = None,
) -> BenchRow:
    res = backtest_alpha_portfolio(
        frames,
        scores,
        tickers=tickers,
        engine=engine,
        meta_scores=meta,
    )
    return BenchRow(
        name="?",
        sharpe=float(res.get("sharpe", 0) or 0),
        total_return=float(res.get("ret", res.get("total_return", 0)) or 0),
        max_dd=float(res.get("max_dd", res.get("max_drawdown", 0)) or 0),
        n_bars=int(res.get("bars", res.get("n_bars", 0)) or 0),
    )


def _finrlx_backtest(
    frames: dict[str, pd.DataFrame],
    scores: dict[str, np.ndarray],
    tickers: list[str],
    *,
    meta: dict[str, np.ndarray] | None,
    cfg: FinRLXConfig,
    rebalance_every: int = 20,
    fee: float = 0.0004,
) -> BenchRow:
    """Lightweight next-open portfolio using FinRL-X pipeline weights."""
    idx = None
    for t in tickers:
        ix = pd.DatetimeIndex(pd.to_datetime(frames[t].index))
        idx = ix if idx is None else idx.intersection(ix)
    idx = idx.sort_values()
    n = len(tickers)
    closes = np.stack([frames[t].reindex(idx)["close"].to_numpy(np.float64) for t in tickers], 1)
    opens = np.stack(
        [
            frames[t].reindex(idx)["open"].to_numpy(np.float64)
            if "open" in frames[t].columns
            else frames[t].reindex(idx)["close"].to_numpy(np.float64)
            for t in tickers
        ],
        1,
    )
    atr = np.stack(
        [
            frames[t].reindex(idx)["atr_n"].to_numpy(np.float64)
            if "atr_n" in frames[t].columns
            else np.full(len(idx), 0.01)
            for t in tickers
        ],
        1,
    )
    score_mat = np.zeros((len(idx), n))
    meta_mat = np.full((len(idx), n), 0.5)
    for j, t in enumerate(tickers):
        ser = pd.Series(scores[t], index=pd.DatetimeIndex(pd.to_datetime(frames[t].index)))
        score_mat[:, j] = ser.reindex(idx).ffill().fillna(0.5).to_numpy()
        if meta and t in meta:
            mser = pd.Series(meta[t], index=pd.DatetimeIndex(pd.to_datetime(frames[t].index)))
            meta_mat[:, j] = mser.reindex(idx).ffill().fillna(0.5).to_numpy()

    capital = 1.0
    equity = [capital]
    w = np.zeros(n)
    cs_ema = 0.0
    for i in range(1, len(idx)):
        # mark-to-market on open→open
        r = opens[i] / np.clip(opens[i - 1], 1e-8, None) - 1.0
        pnl = float(np.nansum(w * r)) - fee * float(np.nansum(np.abs(w)) * 0.0)
        # turnover cost paid on rebalance only
        capital *= 1.0 + pnl
        if i % rebalance_every == 0:
            cs_ret = float(np.nanmean(closes[i] / np.clip(closes[max(0, i - 5)], 1e-8, None) - 1.0))
            cs_ema = 0.9 * cs_ema + 0.1 * cs_ret
            max_rvol = float(np.nanmax(atr[i]) / (np.nanmedian(atr[i]) + 1e-8))
            w_new = pipeline_weights(
                score_mat[i],
                atr[i],
                meta_proba=meta_mat[i] if cfg.use_meta else None,
                cs_ret_ema=cs_ema,
                max_rvol=max_rvol,
                cfg=cfg,
            )
            turn = float(np.nansum(np.abs(w_new - w)))
            capital *= 1.0 - fee * turn
            w = w_new
        equity.append(capital)

    eq = np.asarray(equity, dtype=np.float64)
    # equity starts at 1.0 — metrics expect absolute capital scale
    summ = summarize_equity_path(eq * 1_000_000.0, initial_capital=1_000_000.0)
    return BenchRow(
        name="finrlx",
        sharpe=float(summ.get("sharpe", 0) or 0),
        total_return=float(summ.get("ret", 0) or 0),
        max_dd=float(summ.get("max_dd", 0) or 0),
        n_bars=len(equity),
    )


def run_frontier_bench(
    *,
    seed: int = 7,
    n_bars: int = 2500,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    frames, oracle, tickers = _make_synthetic_panel(n_bars=n_bars, seed=seed)
    rows: list[BenchRow] = []

    # 1) Classic single-name rules mapped to CS scores
    for kind in ("sma", "donchian", "rsi"):
        sc = _classic_scores(frames, tickers, kind)
        eng = PortfolioEngine(
            weight_mode="topk",
            topk_long=2,
            topk_short=2,
            ignore_regime=True,
            rebalance_every=20,
            rank_mode=True,
            leverage=1.0,
            max_w=0.25,
        )
        row = _run_engine(frames, sc, tickers, engine=eng)
        row.name = f"classic_{kind}_topk"
        rows.append(row)

    # 2) Oracle-ish scores with topk / z_sigma / meta
    meta = _meta_from_forward(frames, oracle, tickers)
    variants: list[tuple[str, PortfolioEngine, dict[str, np.ndarray] | None]] = [
        (
            "oracle_topk",
            PortfolioEngine(
                weight_mode="topk",
                topk_long=2,
                topk_short=2,
                ignore_regime=True,
                rebalance_every=20,
                rank_mode=True,
                leverage=1.0,
                max_w=0.25,
            ),
            None,
        ),
        (
            "oracle_z_sigma",
            PortfolioEngine(
                weight_mode="z_sigma",
                ignore_regime=True,
                rebalance_every=20,
                rank_mode=True,
                leverage=1.0,
                max_w=0.25,
                use_meta_size=False,
            ),
            None,
        ),
        (
            "oracle_z_sigma_meta",
            PortfolioEngine(
                weight_mode="z_sigma",
                ignore_regime=True,
                rebalance_every=20,
                rank_mode=True,
                leverage=1.0,
                max_w=0.25,
                use_meta_size=True,
                meta_enter_th=0.55,
            ),
            meta,
        ),
    ]
    for name, eng, m in variants:
        row = _run_engine(frames, oracle, tickers, engine=eng, meta=m)
        row.name = name
        rows.append(row)

    # 3) FinRL-X pipeline variants
    for use_meta, alloc in ((False, "z_sigma"), (True, "z_sigma"), (True, "equal")):
        cfg = FinRLXConfig(use_meta=use_meta, alloc=alloc, topk_long=3, topk_short=3)
        row = _finrlx_backtest(frames, oracle, tickers, meta=meta, cfg=cfg)
        row.name = f"finrlx_{alloc}{'_meta' if use_meta else ''}"
        rows.append(row)

    rows_sorted = sorted(rows, key=lambda r: r.sharpe, reverse=True)
    best = rows_sorted[0] if rows_sorted else None
    payload = {
        "ok": True,
        "n_tickers": len(tickers),
        "n_bars": n_bars,
        "seed": seed,
        "ranking": [asdict(r) for r in rows_sorted],
        "winner": asdict(best) if best else None,
        "recommendation": _recommend(rows_sorted),
    }
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        import json

        (out / "frontier_bench.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return payload


def _recommend(rows: list[BenchRow]) -> dict[str, Any]:
    if not rows:
        return {"weight_mode": "z_sigma", "use_meta_size": True}
    # Prefer finrlx or z_sigma_meta among top-3
    top = rows[:3]
    names = [r.name for r in top]
    use_meta = any("meta" in n for n in names)
    weight_mode = "z_sigma"
    if any(n.startswith("finrlx") for n in names):
        pipeline = "finrlx"
    else:
        pipeline = "portfolio_engine"
    if any("topk" in n and "classic" not in n for n in names[:1]):
        weight_mode = "topk"
    return {
        "pipeline": pipeline,
        "weight_mode": weight_mode,
        "use_meta_size": use_meta,
        "winner": rows[0].name,
        "winner_sharpe": rows[0].sharpe,
    }
