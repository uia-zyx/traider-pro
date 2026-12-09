"""Portfolio path metrics for walk-forward / holdout reports."""
from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

import numpy as np


def max_drawdown(equity: np.ndarray) -> float:
    eq = np.asarray(equity, dtype=np.float64)
    if eq.size == 0:
        return 0.0
    peak = np.maximum.accumulate(eq)
    dd = eq / np.clip(peak, 1e-12, None) - 1.0
    return float(dd.min())


def sharpe_from_returns(
    rets: np.ndarray, *, periods_per_year: float = 252.0
) -> float:
    r = np.asarray(rets, dtype=np.float64)
    r = r[np.isfinite(r)]
    if r.size < 2:
        return 0.0
    mu = float(r.mean())
    sd = float(r.std(ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(mu / sd * math.sqrt(periods_per_year))


def calmar(ann_ret: float, mdd: float) -> float:
    if mdd >= -1e-12:
        return 0.0
    return float(ann_ret / abs(mdd))


def daily_equity_returns(
    equity: np.ndarray,
    day_ids: np.ndarray,
    *,
    initial_capital: float,
) -> np.ndarray:
    """Mark each observed trading day at its last bar, including the first day."""
    eq = np.asarray(equity, dtype=np.float64)
    days = np.asarray(day_ids, dtype=np.int64)
    if eq.size != days.size or np.any(days[1:] < days[:-1]):
        raise ValueError("equity and ordered trading days must be aligned")
    if eq.size == 0:
        return np.empty(0, dtype=np.float64)
    closes = eq[np.r_[days[1:] != days[:-1], True]]
    previous = np.r_[initial_capital, closes[:-1]]
    return np.divide(
        np.maximum(closes, 0.0), previous, out=np.ones_like(closes), where=previous > 0.0,
    ) - 1.0


def trailing_year_performance(
    equity: np.ndarray,
    day_ids: np.ndarray,
    *,
    initial_capital: float | None = None,
) -> dict[str, Any] | None:
    """Measure an observed calendar year of net equity without extrapolation."""
    eq = np.asarray(equity, dtype=np.float64)
    days = np.asarray(day_ids, dtype=np.int64)
    if not eq.size or eq.size != days.size or not np.isfinite(eq).all() or np.any(days[1:] < days[:-1]):
        return None
    epoch = date(1970, 1, 1)
    end = epoch + timedelta(days=int(days[-1]))
    try:
        start = end.replace(year=end.year - 1)
    except ValueError:
        start = end.replace(year=end.year - 1, day=28)
    cutoff = (start - epoch).days
    i = int(np.searchsorted(days, cutoff, side="left"))
    if i == 0:
        if days[0] > cutoff + 3 or initial_capital is None:
            return None
        capital = initial_capital
    else:
        if cutoff - days[i - 1] > 14:
            return None
        capital = float(eq[i - 1])
    samples = np.unique(days[i:])
    if capital <= 0 or samples.size < 200 or np.any(np.diff(np.r_[cutoff, samples]) > 14):
        return None
    return {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "n_days": int(samples.size),
        "ret": float(eq[-1] / capital - 1.0),
        "max_dd": max_drawdown(np.r_[capital, eq[i:]]),
    }


def top_days_profit_share(
    equity: list[float] | np.ndarray,
    *,
    times: list[int] | np.ndarray | None = None,
    top_n: int = 5,
) -> dict[str, float]:
    """Share of positive daily gains coming from the best ``top_n`` days."""
    eq = np.asarray(equity, dtype=np.float64)
    if eq.size < 2:
        return {
            "n_days": 0.0,
            "total_ret": 0.0,
            "top_n_share_of_gains": 0.0,
            "top_n_sum": 0.0,
            "positive_sum": 0.0,
        }
    if times is not None and len(times) == len(eq):
        day_ids = (np.asarray(times, dtype=np.int64) // 86400).astype(np.int64)
        # Last equity of each calendar day, then day-to-day returns.
        order = np.argsort(np.arange(len(eq)))  # sequential
        day_end: dict[int, float] = {}
        for i in order:
            day_end[int(day_ids[i])] = float(eq[i])
        vals = np.asarray([day_end[d] for d in sorted(day_end)], dtype=np.float64)
        if vals.size < 2:
            dr = np.asarray([], dtype=np.float64)
        else:
            dr = vals[1:] / np.clip(vals[:-1], 1e-12, None) - 1.0
    else:
        dr = eq[1:] / np.clip(eq[:-1], 1e-12, None) - 1.0
    gains = dr[dr > 0]
    pos_sum = float(gains.sum()) if gains.size else 0.0
    if gains.size == 0 or pos_sum <= 0:
        top_sum = 0.0
        share = 0.0
    else:
        k = max(1, min(int(top_n), gains.size))
        top_sum = float(np.sort(gains)[-k:].sum())
        share = top_sum / pos_sum
    return {
        "n_days": float(dr.size),
        "total_ret": float(eq[-1] / max(eq[0], 1e-12) - 1.0),
        "top_n_share_of_gains": float(share),
        "top_n_sum": float(top_sum),
        "positive_sum": float(pos_sum),
    }


def summarize_equity_path(
    equity: list[float] | np.ndarray,
    *,
    times: list[int] | np.ndarray | None = None,
    initial_capital: float = 1_000_000.0,
    day_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    eq = np.asarray(equity, dtype=np.float64)
    if eq.size == 0:
        return {
            "ret": 0.0,
            "ann_ret": 0.0,
            "max_dd": 0.0,
            "sharpe": 0.0,
            "calmar": 0.0,
            "n_days": 0,
            "win_days": 0,
            "day_win_rate": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
        }

    total_ret = float(eq[-1] / max(initial_capital, 1e-12) - 1.0)
    mdd = max_drawdown(np.r_[initial_capital, eq])

    # Daily returns from day_ids or unix-day bucketing
    if day_ids is None and times is not None:
        day_ids = (np.asarray(times, dtype=np.int64) // 86400).astype(np.int64)
    if day_ids is not None:
        dr = daily_equity_returns(eq, day_ids, initial_capital=initial_capital)
    else:
        # Undated legacy research paths supply daily observations.
        dr = eq[1:] / np.clip(eq[:-1], 1e-12, None) - 1.0

    wins = dr[dr > 0]
    losses = dr[dr < 0]
    n_days = int(dr.size)
    # Annualize from calendar span if times available
    ann_ret = total_ret
    if times is not None and n_days > 1:
        span_days = max(1.0, (float(times[-1]) - float(times[0])) / 86400.0)
        years = span_days / 365.25
        if years > 1e-6 and (1.0 + total_ret) > 0:
            log_growth = math.log1p(total_ret) / years
            ann_ret = math.expm1(log_growth) if log_growth < 709.0 else float("inf")
    sharpe = sharpe_from_returns(dr, periods_per_year=252.0)
    return {
        "ret": total_ret,
        "ann_ret": ann_ret,
        "max_dd": mdd,
        "sharpe": sharpe,
        "calmar": calmar(ann_ret, mdd),
        "n_days": n_days,
        "win_days": int(wins.size),
        "day_win_rate": float(wins.size / max(1, n_days)),
        "avg_win": float(wins.mean()) if wins.size else 0.0,
        "avg_loss": float(losses.mean()) if losses.size else 0.0,
    }
