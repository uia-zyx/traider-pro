"""Validation-only ranking and sleeve admission for RL policies."""
from __future__ import annotations

import math
from typing import Any

MIN_VAL_TRADES = 5
MAX_VAL_DD = -0.35
TOP_SLEEVES = 6


def finite_metric(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def val_rank_key(row: dict[str, Any]) -> tuple[float, float, float]:
    """Validation-only ordering: trade-adjusted Sharpe, then val return.

    Trade adjustment down-weights lucky one-hold Sharpe spikes without using
    the frozen test split.
    """
    sharpe = row.get("val_stability_sharpe") if "val_windows" in row else row.get("val_sharpe")
    ret = row.get("val_ret")
    n_trades = row.get("val_n_trades")
    trade_factor = 1.0
    if finite_metric(n_trades):
        trade_factor = math.sqrt(min(max(float(n_trades), 1.0), 40.0) / 40.0)
    if not finite_metric(sharpe) or not row.get("val_ok", row.get("ok")):
        adj = -math.inf
    elif sharpe > 0:
        adj = float(sharpe) * trade_factor
    else:
        adj = float(sharpe)
    return (
        adj,
        float(ret) if finite_metric(ret) else -math.inf,
        float(n_trades) if finite_metric(n_trades) else -math.inf,
    )


def passes_val_filter(row: dict[str, Any]) -> bool:
    """Sleeve admission on validation only.

    Requires positive return above the passive-long benchmark, positive Sharpe
    and stability, sufficient filled transitions, and capped drawdown.
    """
    if not row.get("val_ok", row.get("ok")):
        return False
    if row.get("val_bankrupt"):
        return False
    benchmark_ret = row.get("val_benchmark_ret", row.get("val_buy_hold_ret"))
    if not all(finite_metric(value) for value in (row.get("val_ret"), row.get("val_sharpe"), benchmark_ret)):
        return False
    if "val_windows" in row:
        stability = row.get("val_stability_sharpe")
        if not finite_metric(stability) or stability <= 0.0:
            return False
    n_trades = row.get("val_n_trades")
    max_dd = row.get("val_max_dd")
    if not finite_metric(n_trades) or int(n_trades) < MIN_VAL_TRADES:
        return False
    if not finite_metric(max_dd) or float(max_dd) < MAX_VAL_DD:
        return False
    return (
        row["val_ret"] > 0.0
        and row["val_ret"] > benchmark_ret
        and row["val_sharpe"] > 0.0
    )


def select_sleeves(rows: list[dict[str, Any]]) -> list[tuple[dict[str, Any], float]]:
    """Best val-ranked admissible agent per ticker, equal-weighted top sleeves.

    Equal weights reduce concentration on noisy extreme val Sharpe. Ranking
    still uses validation metrics only; returns [] when nothing is admissible.
    """
    best: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not passes_val_filter(row):
            continue
        cur = best.get(row["ticker"])
        if cur is None or val_rank_key(row) > val_rank_key(cur):
            best[row["ticker"]] = row
    chosen = sorted(best.values(), key=val_rank_key, reverse=True)[:TOP_SLEEVES]
    if not chosen:
        return []
    w = 1.0 / float(len(chosen))
    return [(r, w) for r in chosen]
