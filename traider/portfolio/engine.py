"""Deterministic portfolio layer: alpha scores → sparse weights → SimBroker."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from traider.broker.sim import SimBroker
from traider.eval.metrics import summarize_equity_path
from traider.logutil import get_logger
from traider.portfolio.margin import (
    discounts_array,
    implied_leverage,
    margin_usage,
    scale_weights_to_margin,
)
from traider.alpha.meta_label import meta_size_multiplier
from traider.portfolio.finrlx_pipeline import FinRLXConfig, pipeline_weights
from traider.portfolio.neutral import weights_z_over_sigma
from traider.risk.position import PositionManager
from traider.risk.regime import regime_capital_fraction

log = get_logger("traider.portfolio")

MarginMode = Literal["gross", "bcs_discount"]
WeightMode = Literal["topk", "z_sigma", "finrlx"]


@dataclass
class PortfolioEngine:
    """Sparse, low-turnover allocation on top of alpha probabilities."""

    # Defaults = holdout-validated sparse book (tune on pre-holdout, eval on holdout).
    enter_th: float = 0.40
    exit_th: float = 0.35
    fee_rate: float = 0.0003
    slippage: float = 0.0001
    max_bar_participation: float = 0.05
    overnight_borrow_rate: float = 0.0
    overnight_short_rate: float = 0.0
    max_w: float = 0.30
    pt: float = 0.05
    sl: float = 0.025
    allow_short: bool = True
    leverage: float = 1.0
    topk_long: int = 2
    topk_short: int = 2
    rebalance_every: int = 54  # match alpha barrier horizon
    # Shift rebalance grid by this many bars (0..every-1). Phase-0 alone can look lucky;
    # audits should sweep offsets or average staggered sub-books.
    rebalance_offset: int = 0
    weight_eps: float = 0.05
    min_edge: float = 0.0
    rank_mode: bool = True
    min_cs_pct: float = 0.70
    equal_weight: bool = False
    ignore_regime: bool = False
    # topk = legacy sparse book; z_sigma = continuous market-neutral w ∝ z/σ
    weight_mode: WeightMode = "topk"
    # Optional absolute-score gates for rank_mode (None = legacy behaviour).
    # min_score: longs need p >= min_score; max_short_score: shorts need p <= max_short_score.
    min_score: float | None = None
    max_short_score: float | None = None
    # Suppress NEW entries / side flips before this session hour (0 = off).
    # Held positions may stay / exit; audit cycle2 holdout: hour=11 + max_short_score=0.30.
    no_entry_before_hour: int = 0
    # Extra gate for NEW LONG entries only (effective long hour = max(this, no_entry_before_hour)).
    no_long_entry_before_hour: int = 0
    # sticky: already-held names keep their slot ahead of new candidates (fills only
    #   free slots) and the short keep-band mirrors the long one -> far less churn.
    # market_neutral: if only one side has picks, halve the book instead of going
    #   fully directional (alpha is a cross-sectional ranker, not a market timer).
    sticky: bool = False
    market_neutral: bool = False
    # Optional regime gates on NEW entries only (held names / same-side keeps are untouched;
    # None = off). Inputs are the per-rebalance market stats passed to weights_from_scores.
    #   no_new_long_below_med:  no new LONGS when median 5-bar cross-sectional return < value
    #   no_new_short_above_breadth: no new SHORTS when breadth (share of names up over 5 bars) > value
    #   no_new_entry_above_rvol: no new entries (either side) when max ATR/median-ATR > value
    no_new_long_below_med: float | None = None
    no_new_short_above_breadth: float | None = None
    no_new_entry_above_rvol: float | None = None
    # gross: sum(|w|) ≤ leverage; bcs_discount: sum(|w|*d) ≤ margin_budget
    margin_mode: MarginMode = "gross"
    margin_budget: float = 1.0
    default_discount: float = 1.0
    discounts: dict[str, float] = field(default_factory=dict)
    # Meta-label sizing: scale |w| by P(trade succeeds); None / off by default.
    meta_enter_th: float = 0.55
    use_meta_size: bool = False
    # z_sigma: stay flat when cross-sectional score dispersion is too low
    # (no ranking signal → avoid paying spread for noise).
    min_cs_score_std: float = 0.0
    risk: PositionManager = field(default_factory=PositionManager)

    def edge_long(self, p: float) -> float:
        return float(p) * self.pt - (1.0 - float(p)) * self.sl - 2.0 * self.fee_rate

    def edge_short(self, p: float) -> float:
        q = 1.0 - float(p)
        return q * self.pt - (1.0 - q) * self.sl - 2.0 * self.fee_rate

    def weights_from_scores(
        self,
        proba: np.ndarray,
        atr_pct: np.ndarray,
        *,
        breadth_pos: float,
        median_short: float,
        max_rvol: float,
        mean_htf: float,
        mean_adx: float,
        prev_w: np.ndarray | None = None,
        discounts: np.ndarray | None = None,
        bar_hour: int | None = None,
        meta_proba: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.ignore_regime:
            regime = 1.0
        else:
            regime = regime_capital_fraction(
                breadth_pos=breadth_pos,
                median_short_mom=median_short,
                max_rvol=max_rvol,
                mean_htf=mean_htf,
                mean_adx=mean_adx,
            )
        n = len(proba)
        if self.risk.halted:
            return np.zeros(n, dtype=np.float64)

        p = np.asarray(proba, dtype=np.float64)
        atr = np.asarray(atr_pct, dtype=np.float64)
        prev = (
            np.asarray(prev_w, dtype=np.float64)
            if prev_w is not None
            else np.zeros(n, dtype=np.float64)
        )
        if discounts is None:
            d = np.full(n, float(self.default_discount), dtype=np.float64)
        else:
            d = np.asarray(discounts, dtype=np.float64)
            if d.shape[0] != n:
                raise ValueError("discounts length mismatch")

        if self.weight_mode == "finrlx":
            # Frontier bake-off winner: select→z_sigma→meta→timing→risk
            cfg = FinRLXConfig(
                topk_long=max(1, int(self.topk_long)),
                topk_short=max(0, int(self.topk_short)) if self.allow_short else 0,
                gross=float(regime) * float(self.leverage),
                max_name=float(self.max_w),
                alloc="z_sigma",
                use_meta=bool(self.use_meta_size),
                meta_enter_th=float(self.meta_enter_th),
            )
            w = pipeline_weights(
                p,
                np.clip(atr, 1e-6, None),
                meta_proba=meta_proba if self.use_meta_size else None,
                cs_ret_ema=float(median_short),
                max_rvol=float(max_rvol),
                cfg=cfg,
            )
            return w if self.allow_short else w.clip(min=0.0)

        if self.weight_mode == "z_sigma":
            if not self.allow_short:
                prev = prev.clip(min=0.0)
            if float(self.min_cs_score_std) > 0.0 and float(np.nanstd(p)) < float(
                self.min_cs_score_std
            ):
                # Weak cross-section → hold previous book (or flat if none).
                return prev.copy()
            gross = float(regime) * float(self.leverage)
            target = weights_z_over_sigma(
                p, np.clip(atr, 1e-6, None), gross=max(gross, 1e-8), max_name=float(self.max_w)
            )
            if not self.allow_short:
                target = np.clip(target, 0.0, None)
                g = float(np.sum(np.abs(target)))
                if g > 1e-12:
                    target = target * (gross / g)
            # Partial move toward target + deadband: cuts turnover that otherwise
            # dominates the ~0.04 IC edge. First entry (flat book) takes full target.
            # Plan §4.3: ~1/3 path per rebalance.
            if prev_w is not None and float(np.sum(np.abs(prev))) > 1e-12:
                step = 1.0 / 3.0
                w = prev + step * (target - prev)
                delta = w - prev
                w = np.where(np.abs(delta) < float(self.weight_eps), prev, w)
                if self.allow_short:
                    w = w - float(np.mean(w))
                g = float(np.sum(np.abs(w)))
                if g > 1e-12:
                    w = w * (gross / g)
            else:
                w = target
            if self.use_meta_size and meta_proba is not None:
                mult = meta_size_multiplier(meta_proba, enter_th=self.meta_enter_th)
                w = w * mult
                alive = mult > 1e-12
                if self.allow_short and alive.any():
                    w = np.where(alive, w - float(np.mean(w[alive])), 0.0)
                    g = float(np.sum(np.abs(w)))
                    if g > 1e-12:
                        w = w * (gross / g)
            return w

        if self.rank_mode:
            if n < 2 or np.ptp(p) <= 1e-12:
                return np.zeros(n, dtype=np.float64)
            # Give tied scores the same percentile regardless of instrument order.
            cs = (pd.Series(p).rank().to_numpy() - 1.0) / (n - 1)
            long_keep = (prev > 0) & (cs >= max(0.5, self.min_cs_pct - 0.15))
            long_new = cs >= float(self.min_cs_pct)
            long_mask = long_keep | long_new
            # Soft absolute floor: reject clearly low absolute scores
            long_mask &= p >= min(float(self.exit_th), float(self.enter_th) - 0.15)
            if self.min_score is not None:
                long_mask &= p >= float(self.min_score)
        else:
            long_keep = (prev > 0) & (p >= self.exit_th)
            long_new = (p >= self.enter_th) & np.array(
                [self.edge_long(float(x)) >= self.min_edge for x in p]
            )
            long_mask = long_keep | long_new

        short_mask = np.zeros(n, dtype=bool)
        if self.allow_short and self.topk_short > 0:
            if self.rank_mode:
                if self.sticky:
                    short_keep = (prev < 0) & (
                        cs <= 1.0 - max(0.5, float(self.min_cs_pct) - 0.15)
                    )
                else:
                    short_keep = (prev < 0) & (cs <= 0.35)
                short_new = cs <= (1.0 - float(self.min_cs_pct))
                short_mask = short_keep | short_new
                if self.max_short_score is not None:
                    short_mask &= p <= float(self.max_short_score)
            else:
                short_th = 1.0 - self.enter_th
                short_exit = 1.0 - self.exit_th
                short_keep = (prev < 0) & (p <= short_exit)
                short_new = (p <= short_th) & np.array(
                    [self.edge_short(float(x)) >= self.min_edge for x in p]
                )
                short_mask = short_keep | short_new

        w = np.zeros(n, dtype=np.float64)

        # Rank-select longs by score
        long_idx = np.where(long_mask)[0]
        long_pick: list[int] = []
        if long_idx.size:
            order = long_idx[np.argsort(p[long_idx])[::-1]]
            if self.sticky:
                held = prev[order] > 0
                order = np.concatenate([order[held], order[~held]])
            long_pick = order[: max(1, int(self.topk_long))].tolist()

        short_pick: list[int] = []
        if short_mask.any():
            short_idx = np.where(short_mask)[0]
            order = short_idx[np.argsort(p[short_idx])]
            if self.sticky:
                held = prev[order] < 0
                order = np.concatenate([order[held], order[~held]])
            short_pick = order[: max(1, int(self.topk_short))].tolist()

        use_margin = self.margin_mode == "bcs_discount"
        budget = max(1e-12, regime * float(self.margin_budget))
        target_gross = max(1e-12, float(regime) * float(self.leverage))
        n_active = max(1, len(long_pick) + len(short_pick))
        # Name cap must grow with leverage — иначе ×5 режется max_w=0.25 до gross≈1
        name_cap = max(float(self.max_w), target_gross / n_active)

        if self.equal_weight:
            if use_margin:
                # Equal notional; scale so sum(|w|*d) = budget (BCS haircut).
                picks = long_pick + short_pick
                if picks:
                    if long_pick and short_pick:
                        # half margin budget per side
                        for side_picks, sign in ((long_pick, 1.0), (short_pick, -1.0)):
                            d_sum = float(np.sum(d[side_picks]))
                            w_abs = (0.5 * budget) / max(d_sum, 1e-12)
                            for i in side_picks:
                                w[i] = sign * min(name_cap, w_abs)
                    else:
                        d_sum = float(np.sum(d[picks]))
                        w_abs = budget / max(d_sum, 1e-12)
                        for i in long_pick:
                            w[i] = min(name_cap, w_abs)
                        for i in short_pick:
                            w[i] = -min(name_cap, w_abs)
                    w = scale_weights_to_margin(w, d, margin_budget=budget)
            else:
                # Deploy full gross = leverage across selected names (LS book).
                n_long = max(1, len(long_pick)) if long_pick else 0
                n_short = max(1, len(short_pick)) if short_pick else 0
                side_cap = 0.5 * float(self.leverage)  # half gross each side when LS
                if n_long and n_short:
                    wl = side_cap / n_long
                    ws = side_cap / n_short
                elif n_long:
                    wl = float(self.leverage) / n_long
                    ws = 0.0
                else:
                    wl = 0.0
                    ws = float(self.leverage) / max(n_short, 1)
                for i in long_pick:
                    w[i] = min(name_cap, wl)
                for i in short_pick:
                    w[i] = -min(name_cap, ws)
        else:
            for i in long_pick:
                conf = float(np.clip(0.5 + (p[i] - float(np.median(p))), 0.51, 0.99))
                w[i] = min(
                    name_cap,
                    self.risk.size_weight(float(atr[i]), conf, regime),
                )
            for i in short_pick:
                w[i] = -min(
                    name_cap,
                    self.risk.size_weight(float(atr[i]), 1.0 - float(p[i]), regime),
                )
            if use_margin:
                w = scale_weights_to_margin(w, d, margin_budget=budget)

        # Scale to target gross both up and down (раньше ×L только урезал, не увеличивал).
        if not use_margin:
            g = float(np.abs(w).sum())
            if g > 1e-12:
                w = w * (target_gross / g)
            w = np.clip(w, -name_cap, name_cap)
            g2 = float(np.abs(w).sum())
            if g2 > 1e-12 and abs(g2 - target_gross) > 1e-9:
                w = w * (target_gross / g2)
        if self.market_neutral and bool(long_pick) != bool(short_pick):
            w = w * 0.5

        same_side = np.sign(w) * np.sign(prev) > 0
        # Regime gates (new entries / side flips only).
        if self.no_new_entry_above_rvol is not None and max_rvol > float(self.no_new_entry_above_rvol):
            w = np.where(same_side, w, 0.0)
        else:
            if self.no_new_long_below_med is not None and median_short < float(self.no_new_long_below_med):
                w = np.where((w > 0) & ~same_side, 0.0, w)
            if self.no_new_short_above_breadth is not None and breadth_pos > float(
                self.no_new_short_above_breadth
            ):
                w = np.where((w < 0) & ~same_side, 0.0, w)

        # Early-session gate: no new entries / side flips before no_entry_before_hour.
        if bar_hour is not None:
            gate_h = int(self.no_entry_before_hour or 0)
            gate_long_h = max(gate_h, int(self.no_long_entry_before_hour or 0))
            hb = int(bar_hour)
            same_side = np.sign(w) * np.sign(prev) > 0
            if gate_h > 0 and hb < gate_h:
                w = np.where(same_side, w, 0.0)
            elif gate_long_h > 0 and hb < gate_long_h:
                w = np.where((w > 0) & ~same_side, 0.0, w)
        if self.use_meta_size and meta_proba is not None:
            mult = meta_size_multiplier(meta_proba, enter_th=self.meta_enter_th)
            w = w * mult
        return w


def backtest_alpha_portfolio(
    frames: dict[str, pd.DataFrame],
    scores: dict[str, np.ndarray],
    *,
    tickers: list[str],
    initial_capital: float = 1_000_000.0,
    engine: PortfolioEngine | None = None,
    out_dir: str | Path | None = None,
    meta_scores: dict[str, np.ndarray] | None = None,
    include_equity_path: bool = False,
    reserve_exit_cost: bool = False,
) -> dict[str, Any]:
    """Backtest scored bars with next-open fills and lagged liquidity."""
    eng = engine or PortfolioEngine()
    if not tickers:
        raise ValueError("need at least one ticker")
    idx = None
    for t in tickers:
        ix = pd.DatetimeIndex(pd.to_datetime(frames[t].index))
        if ix.hasnans or not ix.is_unique:
            raise ValueError(f"{t}: require unique, valid bar timestamps")
        idx = ix if idx is None else idx.intersection(ix)
    idx = idx.sort_values()
    if idx is None or len(idx) < 10:
        raise ValueError("no overlapping bars")

    n = len(tickers)
    closes = np.stack(
        [frames[t].reindex(idx)["close"].to_numpy(np.float64) for t in tickers], axis=1
    )
    opens = np.stack(
        [
            frames[t].reindex(idx)["open"].to_numpy(np.float64)
            if "open" in frames[t].columns
            else frames[t].reindex(idx)["close"].to_numpy(np.float64)
            for t in tickers
        ],
        axis=1,
    )
    if not np.all(np.isfinite(closes) & (closes > 0) & np.isfinite(opens) & (opens > 0)):
        raise ValueError("backtest requires positive, finite open and close prices")

    vols = np.stack(
        [
            frames[t].reindex(idx)["volume"].to_numpy(np.float64)
            if "volume" in frames[t].columns
            else np.full(len(idx), 1e9)
            for t in tickers
        ],
        axis=1,
    )
    atr_pct = np.stack(
        [
            (
                frames[t].reindex(idx)["atr_n"].to_numpy(np.float64)
                if "atr_n" in frames[t].columns
                else np.full(len(idx), 0.01)
            )
            for t in tickers
        ],
        axis=1,
    )
    score_mat = np.zeros((len(idx), n), dtype=np.float64)
    for j, t in enumerate(tickers):
        s = scores[t]
        if len(s) != len(frames[t]):
            raise ValueError(f"{t}: score count does not match the bar count")
        ser = pd.Series(s, index=pd.DatetimeIndex(pd.to_datetime(frames[t].index)))
        score_mat[:, j] = ser.replace([np.inf, -np.inf], np.nan).reindex(idx).ffill().fillna(0.5).to_numpy()

    meta_mat: np.ndarray | None = None
    if meta_scores is not None and eng.use_meta_size:
        meta_mat = np.full((len(idx), n), 0.5, dtype=np.float64)
        for j, t in enumerate(tickers):
            if t not in meta_scores:
                continue
            ms = meta_scores[t]
            if len(ms) == len(frames[t]):
                ser = pd.Series(ms, index=pd.DatetimeIndex(pd.to_datetime(frames[t].index)))
                meta_mat[:, j] = ser.reindex(idx).ffill().fillna(0.5).to_numpy()

    disc = discounts_array(tickers, eng.discounts, default=eng.default_discount)
    if eng.margin_mode == "bcs_discount":
        # Теоретический потолок нотионала ≈ budget / min(d)
        max_gross = max(
            1.0,
            float(eng.margin_budget) / float(np.min(disc)),
            float(eng.leverage),
        )
    else:
        max_gross = max(1.0, float(eng.leverage))
    broker = SimBroker(
        n,
        fee_rate=eng.fee_rate,
        slippage=eng.slippage,
        max_bar_participation=eng.max_bar_participation,
        max_gross=max_gross,
        margin_mode=eng.margin_mode,
        discounts=disc,
        margin_budget=float(eng.margin_budget),
        overnight_borrow_rate=eng.overnight_borrow_rate,
        overnight_short_rate=eng.overnight_short_rate,
    )
    broker.reset(initial_capital)
    eng.risk.reset()
    eng.risk.on_equity(initial_capital)
    equity: list[float] = [initial_capital]
    times: list[int] = [int(pd.Timestamp(idx[0]).timestamp())]
    weight_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    trades = 0
    total_fees = 0.0
    overnight_cost = 0.0
    target = np.zeros(n, dtype=np.float64)
    every = max(1, int(eng.rebalance_every))
    offset = int(eng.rebalance_offset) % every
    session_dates = (idx.tz_convert("Europe/Moscow") if idx.tz is not None else idx).date

    for i in range(len(idx) - 1):
        overnight_days = (session_dates[i + 1] - session_dates[i]).days
        if overnight_days:
            overnight_cost += broker.apply_overnight(closes[i], days=overnight_days)
        do_rebalance = (
            np.any(broker.shares) if eng.risk.halted else (i - offset) % every == 0
        )
        if do_rebalance:
            p = score_mat[i]
            ret5 = closes[i] / np.clip(closes[max(0, i - 5)], 1e-8, None) - 1.0
            breadth = float(np.mean(ret5 > 0))
            med = float(np.median(ret5))
            rvol = float(
                np.max(
                    atr_pct[i]
                    / np.clip(
                        np.median(atr_pct[max(0, i - 20) : i + 1], axis=0), 1e-6, None
                    )
                )
            )
            raw = eng.weights_from_scores(
                p,
                atr_pct[i],
                breadth_pos=breadth,
                median_short=med,
                max_rvol=max(1.0, rvol),
                mean_htf=float(np.mean(np.sign(ret5))),
                mean_adx=0.25,
                prev_w=broker.weights(closes[i]),
                discounts=disc,
                bar_hour=int(pd.Timestamp(idx[i]).hour),
                meta_proba=None if meta_mat is None else meta_mat[i],
            )
            # Deadband: ignore tiny weight changes once a book is open.
            # First entry (flat book) must take the full target — otherwise
            # |w_i| < weight_eps keeps the book empty forever on mild scores.
            if not eng.risk.halted and float(np.sum(np.abs(target))) > 1e-12:
                delta = np.abs(raw - target)
                keep = delta < float(eng.weight_eps)
                raw = np.where(keep, target, raw)
            raw[np.abs(raw) < 0.01] = 0.0
            target = raw
            fill = opens[i + 1]
            shares_before = broker.shares
            res = broker.rebalance_to_weights(target, fill, bar_volumes=vols[i])
            trades += int(res.n_orders)
            total_fees += float(res.fees_paid)
            ts = int(pd.Timestamp(idx[i + 1]).timestamp())
            dshares = res.shares - shares_before
            for j, tname in enumerate(tickers):
                dq = float(dshares[j])
                if abs(dq) < 1e-9:
                    continue
                side = "buy" if dq > 0 else "sell"
                price = broker.fill_price(float(fill[j]), side=side, i=j)
                trade_rows.append(
                    {
                        "time": ts,
                        "step": int(i),
                        "ticker": tname,
                        "side": side,
                        "qty": abs(dq),
                        "price": price,
                        "score": float(score_mat[i, j]),
                        "weight": float(target[j]),
                        "shares": float(res.shares[j]),
                        "equity": float(res.equity),
                        "fees": abs(dq) * price * eng.fee_rate,
                    }
                )
            wrow: dict[str, Any] = {"time": ts, "step": int(i), "equity": float(res.equity)}
            for j, tname in enumerate(tickers):
                wrow[f"w_{tname}"] = float(target[j])
                wrow[f"s_{tname}"] = float(score_mat[i, j])
            weight_rows.append(wrow)
        eq = broker.equity(closes[i + 1])
        eng.risk.on_equity(eq)
        equity.append(float(eq))
        times.append(int(pd.Timestamp(idx[i + 1]).timestamp()))

    estimated_exit_cost = 0.0
    if reserve_exit_cost:
        for j, shares in enumerate(broker.shares):
            if shares == 0.0:
                continue
            mark = float(closes[-1, j])
            liquidation_price = broker.fill_price(
                mark, side="sell" if shares > 0 else "buy", i=j
            )
            estimated_exit_cost += shares * (mark - liquidation_price)
            estimated_exit_cost += abs(shares) * liquidation_price * eng.fee_rate
        equity[-1] -= estimated_exit_cost

    metrics = summarize_equity_path(equity, times=times, initial_capital=initial_capital)
    metrics["n_trades"] = trades
    metrics["fees_paid"] = total_fees
    metrics["overnight_cost"] = overnight_cost
    if reserve_exit_cost:
        metrics["estimated_exit_cost"] = estimated_exit_cost
    metrics["tickers"] = tickers
    metrics["bars"] = len(idx)
    metrics["engine"] = {
        "enter_th": eng.enter_th,
        "exit_th": eng.exit_th,
        "topk_long": eng.topk_long,
        "topk_short": eng.topk_short,
        "rebalance_every": eng.rebalance_every,
        "rebalance_offset": eng.rebalance_offset,
        "allow_short": eng.allow_short,
        "max_w": eng.max_w,
        "min_edge": eng.min_edge,
        "leverage": eng.leverage,
        "equal_weight": eng.equal_weight,
        "rank_mode": eng.rank_mode,
        "weight_mode": eng.weight_mode,
        "use_meta_size": eng.use_meta_size,
        "meta_enter_th": eng.meta_enter_th,
        "min_score": eng.min_score,
        "max_short_score": eng.max_short_score,
        "no_entry_before_hour": eng.no_entry_before_hour,
        "margin_mode": eng.margin_mode,
        "margin_budget": eng.margin_budget,
        "default_discount": eng.default_discount,
        "margin_usage_last": float(margin_usage(broker.weights(closes[-1]), disc)),
        "max_bar_participation": eng.max_bar_participation,
        "liquidity_proxy": "previous_completed_bar",
        "missing_volume_tickers": [t for t in tickers if "volume" not in frames[t]],
        "close_fill_tickers": [t for t in tickers if "open" not in frames[t]],
        "overnight_borrow_rate": eng.overnight_borrow_rate,
        "overnight_short_rate": eng.overnight_short_rate,
        "kill_dd": eng.risk.kill_dd,
        "risk_halted": eng.risk.halted,
        "implied_max_leverage": float(
            implied_leverage(float(np.min(disc))) * float(eng.margin_budget)
            if eng.margin_mode == "bcs_discount"
            else eng.leverage
        ),
    }
    if include_equity_path:
        metrics["equity_path"] = equity
        metrics["equity_times"] = times
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"time": times, "equity": equity}).to_parquet(out / "equity.parquet")
        trade_parquet = out / "trades.parquet"
        trade_csv = out / "trades.csv"
        if trade_rows or trade_parquet.exists() or trade_csv.exists():
            trades_frame = pd.DataFrame(
                trade_rows,
                columns=["time", "step", "ticker", "side", "qty", "price", "score", "weight", "shares", "equity", "fees"],
            )
            trades_frame.to_parquet(trade_parquet)
            trades_frame.to_csv(trade_csv, index=False)
        weights_path = out / "weights.parquet"
        if weight_rows or weights_path.exists():
            weight_columns = ["time", "step", "equity"] + [
                f"{prefix}_{ticker}" for ticker in tickers for prefix in ("w", "s")
            ]
            pd.DataFrame(weight_rows, columns=weight_columns).to_parquet(weights_path)
        (out / "metrics.json").write_text(
            __import__("json").dumps(metrics, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    log.info(
        "backtest ret=%.3f sharpe=%.2f mdd=%.3f trades=%s",
        metrics["ret"],
        metrics["sharpe"],
        metrics["max_dd"],
        trades,
    )
    return metrics
