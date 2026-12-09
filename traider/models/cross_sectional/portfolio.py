"""Causal long-only allocation and daily next-open simulation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from traider.eval.metrics import summarize_equity_path, trailing_year_performance


@dataclass(frozen=True)
class PortfolioConfig:
    initial_capital: float = 1_000_000.0
    top_k: int = 3
    max_weight: float = 0.25
    max_exposure: float = 1.0
    fee_bps: float = 3.0
    slippage_bps: float = 1.0
    min_score: float | None = None
    min_market_breadth: float | None = None
    rebalance_every: int = 1
    reserve_exit_cost: bool = True
    carry_halts: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.initial_capital) or self.initial_capital <= 0:
            raise ValueError("initial_capital must be finite and positive")
        for name in ("top_k", "rebalance_every"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 <= self.max_weight <= 1 or not 0 <= self.max_exposure <= 1:
            raise ValueError("max_weight and max_exposure must be fractions between zero and one")
        if not 0 <= self.fee_bps < 10_000 or not 0 <= self.slippage_bps < 10_000:
            raise ValueError("fee_bps and slippage_bps must be nonnegative and below 10,000")
        for name in ("min_score", "min_market_breadth"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be finite when supplied")


@dataclass(frozen=True)
class PortfolioResult:
    dates: tuple[str, ...]
    equity: np.ndarray
    open_equity: np.ndarray
    post_open_equity: np.ndarray
    cash: np.ndarray
    weights: np.ndarray
    initial_capital: float
    n_orders: int
    turnover: float
    fees_paid: float
    slippage_paid: float
    estimated_exit_cost: float
    unfilled_orders: int
    unfilled_openings: tuple[tuple[str, str], ...]
    market_filtered_signals: int
    missing_breadth_signals: int
    stale_open_marks: int
    stale_close_marks: int
    stale_mark_samples: tuple[tuple[str, str, str], ...]
    blocked_sales: int
    blocked_sale_openings: tuple[tuple[str, str], ...]
    blocked_buys: int
    frozen_exposure_breaches: int
    ending_stale_weight: float

    def to_metrics(self) -> dict[str, Any]:
        day_ids = np.asarray(self.dates, dtype="datetime64[D]").astype(np.int64)
        marks = np.column_stack((self.open_equity, self.post_open_equity, self.equity)).ravel()
        mark_days = np.repeat(day_ids, 3)
        metrics = summarize_equity_path(
            marks, times=mark_days * 86400, initial_capital=self.initial_capital
        )
        return {
            **metrics,
            "start": self.dates[0],
            "end": self.dates[-1],
            "n_trades": self.n_orders,
            "n_orders": self.n_orders,
            "turnover": self.turnover,
            "average_exposure": float(self.weights.sum(axis=1).mean()),
            "invested_sessions": int(np.count_nonzero(self.weights.sum(axis=1) > 1e-8)),
            "fees_paid": self.fees_paid,
            "slippage_paid": self.slippage_paid,
            "estimated_exit_cost": self.estimated_exit_cost,
            "total_cost": self.fees_paid + self.slippage_paid + self.estimated_exit_cost,
            "unfilled_orders": self.unfilled_orders,
            "unfilled_openings": [
                {"date": date, "ticker": ticker} for date, ticker in self.unfilled_openings
            ],
            "market_filtered_signals": self.market_filtered_signals,
            "missing_breadth_signals": self.missing_breadth_signals,
            "stale_marks": self.stale_open_marks + self.stale_close_marks,
            "stale_open_marks": self.stale_open_marks,
            "stale_close_marks": self.stale_close_marks,
            "stale_mark_samples": [
                {"date": date, "ticker": ticker, "mark": mark}
                for date, ticker, mark in self.stale_mark_samples
            ],
            "blocked_sales": self.blocked_sales,
            "blocked_sale_openings": [
                {"date": date, "ticker": ticker} for date, ticker in self.blocked_sale_openings
            ],
            "blocked_buys": self.blocked_buys,
            "frozen_exposure_breaches": self.frozen_exposure_breaches,
            "ending_stale_weight": self.ending_stale_weight,
            "drawdown_marks": "open_before_trades_open_after_trades_close",
            "trailing_year": trailing_year_performance(
                marks, mark_days, initial_capital=self.initial_capital
            ),
        }


def _target_weights(
    scores: np.ndarray, known_close: np.ndarray, config: PortfolioConfig
) -> np.ndarray:
    eligible = known_close & np.isfinite(scores)
    if config.min_score is not None:
        eligible &= scores >= config.min_score
    candidates = np.flatnonzero(eligible)
    weights = np.zeros(len(scores), dtype=np.float64)
    if candidates.size:
        # Stable ordering makes ties reproducible in the supplied universe order.
        order = np.argsort(-scores[candidates], kind="stable")[: config.top_k]
        weights[candidates[order]] = min(config.max_weight, config.max_exposure / len(order))
    return weights


def _nav_after_costs(
    nav: float, old_values: np.ndarray, target: np.ndarray, buy_rate: float, sell_rate: float
) -> float:
    """Solve NAV + costs(target weights × NAV) = opening NAV."""
    if buy_rate == 0.0 and sell_rate == 0.0:
        return nav
    after = nav
    for _ in range(len(target) + 1):
        # Between buy/sell breakpoints the cost equation is linear. Starting
        # from zero cost finds the solution by moving through those breakpoints.
        coeff = np.where(target * after >= old_values, buy_rate, -sell_rate)
        next_after = (nav + float(coeff @ old_values)) / (1.0 + float(coeff @ target))
        if next_after >= after or after - next_after <= nav * 1e-14:
            return min(after, next_after)
        after = next_after
    return after


def _allocate_with_frozen(
    nav: float,
    old_values: np.ndarray,
    target: np.ndarray,
    frozen_value: float,
    max_exposure: float,
    buy_rate: float,
    sell_rate: float,
) -> np.ndarray:
    """Reserve exposure for frozen shares and fund remaining targets net of costs."""
    weight_sum = float(target.sum())
    if weight_sum == 0.0:
        return np.zeros_like(target)
    if (max_exposure - weight_sum) * nav >= frozen_value:
        net_nav = _nav_after_costs(nav, old_values, target, buy_rate, sell_rate)
        if (max_exposure - weight_sum) * net_nav >= frozen_value:
            return target * net_nav

    low, high = 0.0, nav
    for _ in range(40):
        trial = 0.5 * (low + high)
        scale = min(trial, max(0.0, max_exposure * trial - frozen_value) / weight_sum)
        delta = target * scale - old_values
        cost = float(np.where(delta >= 0, delta * buy_rate, -delta * sell_rate).sum())
        if trial + cost <= nav:
            low = trial
        else:
            high = trial
    scale = min(low, max(0.0, max_exposure * low - frozen_value) / weight_sum)
    return target * scale


def simulate_portfolio(
    scores: np.ndarray,
    open_prices: np.ndarray,
    close_prices: np.ndarray,
    dates: Sequence[Any],
    *,
    config: PortfolioConfig | None = None,
    exposure_scale: np.ndarray | None = None,
    market_breadth: np.ndarray | None = None,
    tickers: Sequence[str] | None = None,
) -> PortfolioResult:
    """Trade close-t forecasts at the next open and mark equity at each close.

    All matrices share the shape (dates, assets). Breadth, when enabled, is
    observed on the signal date. Allocation limits apply after trading and
    its costs at the opening mark. Close weights can drift with market prices.
    With carry_halts enabled, absent quotes on holdings use the last observed
    market mark and prevent execution until a valid open is available.
    """
    cfg = config if config is not None else PortfolioConfig()
    scores = np.asarray(scores, dtype=np.float64)
    opening = np.asarray(open_prices, dtype=np.float64)
    closing = np.asarray(close_prices, dtype=np.float64)
    if (
        scores.ndim != 2
        or not scores.size
        or opening.shape != scores.shape
        or closing.shape != scores.shape
    ):
        raise ValueError("scores, opens and closes must be aligned non-empty (dates, assets) matrices")
    n_days, n_assets = scores.shape
    daily = pd.DatetimeIndex(dates)
    if len(daily) != n_days or daily.hasnans:
        raise ValueError("dates must contain one valid date per row")
    date_labels = tuple(daily.strftime("%Y-%m-%d"))
    if any(left >= right for left, right in zip(date_labels, date_labels[1:])):
        raise ValueError("dates must be unique and increasing")
    names = tuple(tickers) if tickers is not None else tuple(str(i) for i in range(n_assets))
    if len(names) != n_assets or len(set(names)) != n_assets:
        raise ValueError("tickers must identify each asset column uniquely")

    breadth = None if market_breadth is None else np.asarray(market_breadth, dtype=np.float64)
    if breadth is not None and breadth.shape != (n_days,):
        raise ValueError("market_breadth must contain one value per date")
    if cfg.min_market_breadth is not None and breadth is None:
        raise ValueError("market_breadth is required when the breadth filter is enabled")
    if exposure_scale is not None:
        exposure_scale = np.asarray(exposure_scale, dtype=np.float64)
        if exposure_scale.shape != (n_days,) or not np.isfinite(exposure_scale).all() or (
            (exposure_scale < 0) | (exposure_scale > 1)
        ).any():
            raise ValueError("exposure_scale must contain one fraction in [0, 1] per date")
    valid_open = np.isfinite(opening) & (opening > 0)
    valid_close = np.isfinite(closing) & (closing > 0)
    fee = cfg.fee_bps / 10_000
    slip = cfg.slippage_bps / 10_000
    buy_rate = slip + fee * (1 + slip)
    sell_rate = slip + fee * (1 - slip)
    cash = float(cfg.initial_capital)
    shares = np.zeros(n_assets)
    last_mark = np.full(n_assets, np.nan)
    equity = np.empty(n_days)
    open_equity = np.empty(n_days)
    post_open_equity = np.empty(n_days)
    cash_path = np.empty(n_days)
    weights = np.empty_like(scores)
    n_orders = unfilled_count = filtered = missing_breadth = 0
    stale_open_marks = stale_close_marks = blocked_sales = blocked_buys = frozen_breaches = 0
    unfilled_samples: list[tuple[str, str]] = []
    blocked_sale_samples: list[tuple[str, str]] = []
    stale_samples: list[tuple[str, str, str]] = []
    turnover = fees = slippage = 0.0

    for i, date in enumerate(date_labels):
        open_equity[i] = post_open_equity[i] = cash
        if i:
            frozen = (shares > 0) & ~valid_open[i]
            prices = np.where(valid_open[i], opening[i], 1.0)
            if frozen.any():
                assets = np.flatnonzero(frozen)
                if not cfg.carry_halts or not np.isfinite(last_mark[frozen]).all():
                    held_names = ", ".join(names[j] for j in assets)
                    raise ValueError(f"{date}: missing opening price for held asset(s) {held_names}")
                stale_open_marks += len(assets)
                stale_samples.extend(
                    (date, names[j], "open") for j in assets[: 20 - len(stale_samples)]
                )
                prices[frozen] = last_mark[frozen]
            old_values = shares * prices
            nav = cash + float(old_values.sum())
            if not np.isfinite(nav) or nav <= 0:
                raise ValueError(f"{date}: invalid opening equity")
            open_equity[i] = post_open_equity[i] = nav
            signal_day = i - 1
            if signal_day % cfg.rebalance_every == 0:
                breadth_ok = True
                if breadth is not None and cfg.min_market_breadth is not None:
                    value = breadth[signal_day]
                    breadth_ok = bool(np.isfinite(value) and value >= cfg.min_market_breadth)
                    filtered += int(not breadth_ok)
                    missing_breadth += int(not np.isfinite(value))
                target = (
                    _target_weights(scores[signal_day], valid_close[signal_day], cfg)
                    if breadth_ok else np.zeros(n_assets)
                )
                exposure = cfg.max_exposure
                if exposure_scale is not None:
                    scale = exposure_scale[signal_day]
                    target *= scale
                    exposure *= scale
                missing = (target > 0) & ~valid_open[i] & ~frozen
                if missing.any():
                    unavailable = np.flatnonzero(missing)
                    unfilled_count += len(unavailable)
                    unfilled_samples.extend(
                        (date, names[j]) for j in unavailable[: 20 - len(unfilled_samples)]
                    )
                    target[missing] = 0.0

                if frozen.any():
                    frozen_value = float(old_values[frozen].sum())
                    wanted = target[frozen]
                    target[frozen] = 0.0
                    tradable_values = np.where(frozen, 0.0, old_values)
                    new_values = _allocate_with_frozen(
                        nav, tradable_values, target, frozen_value,
                        exposure, buy_rate, sell_rate,
                    )
                    new_values[frozen] = old_values[frozen]
                else:
                    net_nav = _nav_after_costs(nav, old_values, target, buy_rate, sell_rate)
                    new_values = target * net_nav
                delta = new_values - old_values
                traded = np.abs(delta)
                traded_notional = float(traded.sum())
                slippage_today = traded_notional * slip
                fees_today = float((traded * np.where(delta >= 0, 1 + slip, 1 - slip)).sum()) * fee
                cash = nav - float(new_values.sum()) - fees_today - slippage_today
                if cash < -nav * 1e-10:
                    raise RuntimeError(f"{date}: trade allocation exceeded available cash")
                cash = max(0.0, cash)
                post_open_equity[i] = cash + float(new_values.sum())
                if frozen.any():
                    frozen_ids = np.flatnonzero(frozen)
                    frozen_delta = wanted * post_open_equity[i] - old_values[frozen]
                    sellers = frozen_ids[frozen_delta < -nav * 1e-12]
                    blocked_sales += len(sellers)
                    blocked_buys += int(np.count_nonzero(frozen_delta > nav * 1e-12))
                    blocked_sale_samples.extend(
                        (date, names[j]) for j in sellers[: 20 - len(blocked_sale_samples)]
                    )
                    frozen_breaches += int(frozen_value > exposure * post_open_equity[i] + nav * 1e-12)
                    # Preserve the frozen share count exactly, even after repeated halts.
                    shares[~frozen] = new_values[~frozen] / prices[~frozen]
                else:
                    shares = new_values / prices
                n_orders += int(np.count_nonzero(traded > nav * 1e-12))
                turnover += traded_notional / nav
                fees += fees_today
                slippage += slippage_today

        missing = (shares > 0) & ~valid_close[i]
        close_marks = np.where(valid_close[i], closing[i], 1.0)
        last_mark[valid_open[i]] = opening[i, valid_open[i]]
        if missing.any():
            assets = np.flatnonzero(missing)
            if not cfg.carry_halts or not np.isfinite(last_mark[missing]).all():
                held_names = ", ".join(names[j] for j in assets)
                raise ValueError(f"{date}: missing closing price for held asset(s) {held_names}")
            stale_close_marks += len(assets)
            stale_samples.extend(
                (date, names[j], "close") for j in assets[: 20 - len(stale_samples)]
            )
            close_marks[missing] = last_mark[missing]
        closing_values = shares * close_marks
        last_mark[valid_close[i]] = closing[i, valid_close[i]]
        cash_path[i] = cash
        equity[i] = cash + closing_values.sum()
        if not np.isfinite(equity[i]) or equity[i] <= 0:
            raise ValueError(f"{date}: invalid portfolio equity")
        weights[i] = closing_values / equity[i]

    estimated_exit_cost = float((equity[-1] - cash) * sell_rate) if cfg.reserve_exit_cost else 0.0
    equity[-1] -= estimated_exit_cost
    return PortfolioResult(
        dates=date_labels,
        equity=equity,
        open_equity=open_equity,
        post_open_equity=post_open_equity,
        cash=cash_path,
        weights=weights,
        initial_capital=cfg.initial_capital,
        n_orders=n_orders,
        turnover=turnover,
        fees_paid=fees,
        slippage_paid=slippage,
        estimated_exit_cost=estimated_exit_cost,
        unfilled_orders=unfilled_count + blocked_sales + blocked_buys,
        unfilled_openings=tuple(unfilled_samples),
        market_filtered_signals=filtered,
        missing_breadth_signals=missing_breadth,
        stale_open_marks=stale_open_marks,
        stale_close_marks=stale_close_marks,
        stale_mark_samples=tuple(stale_samples),
        blocked_sales=blocked_sales,
        blocked_sale_openings=tuple(blocked_sale_samples),
        blocked_buys=blocked_buys,
        frozen_exposure_breaches=frozen_breaches,
        ending_stale_weight=float(weights[-1, ~valid_close[-1]].sum()),
    )
