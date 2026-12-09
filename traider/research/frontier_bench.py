"""Frontier algorithm smoke benchmark on a synthetic panel.

Compares classic rules, topk, z_sigma, meta-size, and FinRL-X-style pipeline
under one fill model (next-bar open, fee+slip).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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
    n_trades: int = 0
    n_days: int = 0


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
    planted_scores: dict[str, np.ndarray] = {}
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
        # Latent simulation input. Normalize with a prefix-only history.
        latent = pd.Series(a)
        rolling = latent.rolling(120, min_periods=20)
        z = (latent - rolling.mean()) / (rolling.std() + 1e-8)
        planted_scores[t] = (0.5 + 0.5 * np.tanh(z.fillna(0.0))).to_numpy()
    return frames, planted_scores, tickers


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
    """Rolling hit rate whose underlying return has matured at the decision bar."""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    out: dict[str, np.ndarray] = {}
    for t in tickers:
        close = frames[t]["close"].reset_index(drop=True).astype(float)
        entry = (
            frames[t]["open"].reset_index(drop=True).shift(-1)
            if "open" in frames[t]
            else close
        )
        forward = close.shift(-horizon) / entry - 1.0
        side = pd.Series(np.sign(scores[t] - 0.5))
        hit = (side * forward > 0).where(forward.notna() & side.notna() & side.ne(0))
        observed_hit = hit.shift(horizon)
        out[t] = observed_hit.rolling(50, min_periods=10).mean().fillna(0.5).to_numpy()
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
        n_trades=int(res["n_trades"]),
        n_days=int(res["n_days"]),
    )


class FinRLXResearchEngine(PortfolioEngine):
    """Run allocator variants through the same broker as other signal families."""

    def __init__(
        self,
        cfg: FinRLXConfig,
        *,
        rebalance_every: int,
        fee_rate: float = 0.0003,
        slippage: float = 0.0001,
        overnight_borrow_rate: float = 0.0,
        overnight_short_rate: float = 0.0,
    ) -> None:
        super().__init__(
            weight_mode="finrlx",
            rebalance_every=rebalance_every,
            fee_rate=fee_rate,
            slippage=slippage,
            overnight_borrow_rate=overnight_borrow_rate,
            overnight_short_rate=overnight_short_rate,
            ignore_regime=True,
            leverage=cfg.gross,
            max_w=cfg.max_name,
            topk_long=cfg.topk_long,
            topk_short=cfg.topk_short,
            use_meta_size=cfg.use_meta,
            meta_enter_th=cfg.meta_enter_th,
        )
        self.cfg = cfg
        self.market_momentum = 0.0

    def weights_from_scores(
        self, proba: np.ndarray, atr_pct: np.ndarray, *,
        median_short: float, max_rvol: float,
        meta_proba: np.ndarray | None = None, **kwargs: Any,
    ) -> np.ndarray:
        if self.risk.halted:
            return np.zeros_like(proba)
        alpha = 2.0 / (max(1, self.cfg.timing_ema) + 1.0)
        self.market_momentum += alpha * (median_short - self.market_momentum)
        return pipeline_weights(
            proba, np.clip(atr_pct, 1e-6, None), meta_proba=meta_proba,
            cs_ret_ema=self.market_momentum, max_rvol=max_rvol, cfg=self.cfg,
        )


def _finrlx_backtest(
    frames: dict[str, pd.DataFrame],
    scores: dict[str, np.ndarray],
    tickers: list[str],
    *,
    meta: dict[str, np.ndarray] | None,
    cfg: FinRLXConfig,
    rebalance_every: int = 20,
) -> BenchRow:
    row = _run_engine(
        frames, scores, tickers,
        engine=FinRLXResearchEngine(cfg, rebalance_every=rebalance_every),
        meta=meta,
    )
    row.name = "finrlx"
    return row


def run_frontier_bench(
    *,
    seed: int = 7,
    n_bars: int = 2500,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    frames, planted, tickers = _make_synthetic_panel(n_bars=n_bars, seed=seed)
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

    # 2) Latent simulation input with topk / z_sigma / meta
    meta = _meta_from_forward(frames, planted, tickers)
    variants: list[tuple[str, PortfolioEngine, dict[str, np.ndarray] | None]] = [
        (
            "planted_topk",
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
            "planted_z_sigma",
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
            "planted_z_sigma_meta",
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
        row = _run_engine(frames, planted, tickers, engine=eng, meta=m)
        row.name = name
        rows.append(row)

    # 3) FinRL-X pipeline variants
    for use_meta, alloc in ((False, "z_sigma"), (True, "z_sigma"), (True, "equal")):
        cfg = FinRLXConfig(use_meta=use_meta, alloc=alloc, topk_long=3, topk_short=3)
        row = _finrlx_backtest(frames, planted, tickers, meta=meta, cfg=cfg)
        row.name = f"finrlx_{alloc}{'_meta' if use_meta else ''}"
        rows.append(row)

    rows_sorted = sorted(rows, key=lambda r: r.sharpe, reverse=True)
    best = rows_sorted[0] if rows_sorted else None
    payload = {
        "ok": True,
        "n_tickers": len(tickers),
        "n_bars": n_bars,
        "seed": seed,
        "evidence": "synthetic_smoke",
        "execution": {
            "fill": "next_open",
            "liquidity": "previous_completed_bar",
            "fee_rate": 0.0003,
            "slippage": 0.0001,
            "overnight_borrow_rate": 0.0,
            "overnight_short_rate": 0.0,
        },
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
    winner = rows[0] if rows else None
    return {
        "evidence": "synthetic_smoke",
        "deployable": False,
        "winner": winner.name if winner else None,
        "winner_sharpe": winner.sharpe if winner else None,
    }
