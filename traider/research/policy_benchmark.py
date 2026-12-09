"""Chronological research benchmark for long/cash policies on MOEX archives.

Run with `python -m traider.research.policy_benchmark --data-dir data`.
All candidates fill at the first common open of a date, using inputs through
the preceding date. Portfolio returns are measured until the following common
open. Prices use raw exchange quotes and exclude dividends.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from traider.data.moex import load_backup_ohlcv
from traider.eval.metrics import max_drawdown, sharpe_from_returns

BASELINES = ("cash", "equal_weight", "relative_strength")
CANDIDATES = ("trend_top_1", "trend_top_2", "ridge", "ridge_cost_gate", "hist_gradient")
SYMBOLS = ("GAZP", "LKOH", "SBER")
FEE_BPS = 10.0
STRESS_BPS = 20.0
VALIDATION_MONTHS = 6
FOLD_MONTHS = 6


@dataclass(frozen=True)
class PathResult:
    daily_returns: np.ndarray
    turnover: float
    n_orders: int
    invested_fraction: float

    def metrics(self) -> dict[str, float | int]:
        equity = np.cumprod(1.0 + self.daily_returns)
        return {
            "sharpe": sharpe_from_returns(self.daily_returns),
            "ret": float(equity[-1] - 1.0),
            "max_dd": max_drawdown(np.r_[1.0, equity]),
            "n_days": len(equity),
            "turnover": self.turnover,
            "n_orders": self.n_orders,
            "invested_fraction": self.invested_fraction,
        }


def simulate(weights: np.ndarray, asset_returns: np.ndarray, *, fee_bps: float) -> PathResult:
    """Rebalance against drifted positions and charge entry, rebalance and exit."""
    weights = np.asarray(weights, dtype=float)
    asset_returns = np.asarray(asset_returns, dtype=float)
    if weights.ndim != 2 or weights.shape != asset_returns.shape or not len(weights):
        raise ValueError("weights and asset returns must be nonempty aligned matrices")
    if (
        not np.isfinite(weights).all() or not np.isfinite(asset_returns).all()
        or np.any(weights < 0.0) or np.any(weights.sum(axis=1) > 1.0 + 1e-12)
        or np.any(asset_returns <= -1.0) or not 0.0 <= fee_bps < 1000.0
    ):
        raise ValueError("invalid long-only weights, returns or trading costs")

    fee = fee_bps / 10_000.0
    current = np.zeros(weights.shape[1], dtype=float)
    returns = np.empty(len(weights))
    turnover = 0.0
    n_orders = 0
    for i, (target, observed) in enumerate(zip(weights, asset_returns, strict=True)):
        if fee:
            # Target weights apply to equity after costs. Solve the fee/net-equity
            # fixed point so opening a fully invested account never borrows cash.
            net = 1.0
            for _ in range(10):
                net = 1.0 - fee * np.abs(target * net - current).sum()
        else:
            net = 1.0
        trades = np.abs(target * net - current)
        turnover += float(trades.sum())
        n_orders += int(np.count_nonzero(trades > 1e-8))
        portfolio_growth = 1.0 + float(target @ observed)
        returns[i] = net * portfolio_growth - 1.0
        current = target * (1.0 + observed) / portfolio_growth

    exit_turnover = float(current.sum())
    turnover += exit_turnover
    n_orders += int(np.count_nonzero(current > 1e-8))
    returns[-1] = (1.0 + returns[-1]) * (1.0 - fee * exit_turnover) - 1.0
    return PathResult(returns, turnover, n_orders, float((weights.sum(axis=1) > 0.0).mean()))


def load_daily_panel(data_dir: Path, symbols: tuple[str, ...]) -> pd.DataFrame:
    """Aggregate the intersection of exact MOEX local timestamps for all symbols."""
    bars = {}
    fields = ["open", "high", "low", "close", "volume"]
    for symbol in symbols:
        frame = load_backup_ohlcv(symbol, data_dir, interval=10)
        if frame is None or frame.empty:
            raise ValueError(f"No MOEX 10m archive for {symbol} under {data_dir}")
        frame = frame.set_index("begin")[fields].astype(float)
        valid = (
            np.isfinite(frame).all(axis=1) & (frame[fields[:4]] > 0.0).all(axis=1)
            & (frame["high"] >= frame[["open", "close"]].max(axis=1))
            & (frame["low"] <= frame[["open", "close"]].min(axis=1))
            & (frame["volume"] >= 0.0)
        )
        bars[symbol] = frame.loc[valid]
    shared = pd.concat(bars, axis=1, join="inner").sort_index()
    if shared.empty:
        raise ValueError("Archives have no common valid timestamps")
    dates = shared.index.normalize()
    blocks = {}
    for symbol in symbols:
        blocks[symbol] = shared[symbol].groupby(dates).agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        )
    return pd.concat(blocks, axis=1)


@dataclass(frozen=True)
class LearningPanel:
    dates: pd.DatetimeIndex
    realized_dates: pd.DatetimeIndex
    inputs: np.ndarray
    returns: np.ndarray
    momentum: np.ndarray
    trend: np.ndarray
    market_trend: np.ndarray


def prepare_learning_panel(daily: pd.DataFrame) -> LearningPanel:
    close = daily.xs("close", level=1, axis=1)
    open_ = daily.xs("open", level=1, axis=1)
    high = daily.xs("high", level=1, axis=1)
    low = daily.xs("low", level=1, axis=1)
    volume = daily.xs("volume", level=1, axis=1)
    daily_move = close.pct_change()
    momentum = close.pct_change(20)
    trend = close.pct_change(60)
    market = momentum.mean(axis=1)
    breadth = (momentum > 0.0).mean(axis=1).to_numpy()
    features = [
        daily_move.to_numpy(),
        close.pct_change(5).to_numpy(),
        momentum.to_numpy(),
        trend.to_numpy(),
        daily_move.rolling(20).std().to_numpy(),
        ((high - low) / close).rolling(10).mean().to_numpy(),
        (np.log1p(volume) - np.log1p(volume).rolling(20).mean()).to_numpy(),
        momentum.sub(market, axis=0).to_numpy(),
        np.repeat(market.to_numpy()[:, None], close.shape[1], axis=1),
        np.repeat(breadth[:, None], close.shape[1], axis=1),
    ]
    # Signal at close(i-1), execution at open(i), payoff at open(i+1).
    inputs = np.stack(features, axis=2)[:-2]
    targets = open_.to_numpy()[2:] / open_.to_numpy()[1:-1] - 1.0
    valid = np.isfinite(inputs).all(axis=(1, 2)) & np.isfinite(targets).all(axis=1)
    return LearningPanel(
        pd.DatetimeIndex(daily.index[1:-1][valid]),
        pd.DatetimeIndex(daily.index[2:][valid]),
        inputs[valid],
        targets[valid],
        momentum.to_numpy()[:-2][valid],
        trend.to_numpy()[:-2][valid],
        market.to_numpy()[:-2][valid],
    )


def _weights(scores: np.ndarray, eligible: np.ndarray, *, top: int) -> np.ndarray:
    rank = np.argsort(-np.where(eligible, scores, -np.inf), axis=1, kind="stable")[:, :top]
    selected = np.zeros_like(eligible)
    np.put_along_axis(selected, rank, True, axis=1)
    selected &= eligible
    return selected / np.maximum(1, selected.sum(axis=1, keepdims=True))


def _fixed_policies(panel: LearningPanel) -> dict[str, np.ndarray]:
    strength = panel.momentum
    everyone = np.ones_like(strength, dtype=bool)
    bullish = (strength > 0.0) & (panel.trend > 0.0) & (panel.market_trend[:, None] > 0.0)
    return {
        "cash": np.zeros_like(strength),
        "equal_weight": np.full_like(strength, 1.0 / strength.shape[1]),
        "relative_strength": _weights(strength, everyone, top=1),
        "trend_top_1": _weights(strength, bullish, top=1),
        "trend_top_2": _weights(strength, bullish, top=2),
    }


def _fit_models(
    panel: LearningPanel, train: np.ndarray,
) -> dict[str, Pipeline | HistGradientBoostingRegressor]:
    x = panel.inputs
    n_features = x.shape[2]
    targets = panel.returns[train].ravel()
    train_x = x[train].reshape(-1, n_features)

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=30.0))
    tree = HistGradientBoostingRegressor(
        max_iter=80, max_leaf_nodes=7, min_samples_leaf=40, l2_regularization=1.0,
        learning_rate=0.05, early_stopping=False, random_state=0,
    )
    ridge.fit(train_x, targets)
    tree.fit(train_x, targets)
    return {
        "ridge": ridge,
        "ridge_cost_gate": ridge,
        "hist_gradient": tree,
    }


def _allocations(
    name: str, panel: LearningPanel, mask: np.ndarray, fixed: dict[str, np.ndarray],
    models: dict[str, Pipeline | HistGradientBoostingRegressor],
) -> np.ndarray:
    if name in fixed:
        return fixed[name][mask]
    inputs = panel.inputs[mask]
    scores = models[name].predict(inputs.reshape(-1, inputs.shape[2])).reshape(inputs.shape[:2])
    hurdle = 0.0 if name == "ridge" else 2 * FEE_BPS / 10_000
    return _weights(scores, scores > hurdle, top=1)


def split_masks(
    panel: LearningPanel, val_start: pd.Timestamp, test_start: pd.Timestamp, test_end: pd.Timestamp,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Outcome timestamps at partition boundaries belong to the next partition."""
    train = panel.realized_dates < val_start
    validation = (panel.dates >= val_start) & (panel.realized_dates < test_start)
    test = (panel.dates >= test_start) & (panel.realized_dates < test_end)
    return train, validation, test


def _validation_rank(result: PathResult, stress: PathResult) -> float | None:
    metrics = result.metrics()
    if metrics["ret"] <= 0.0 or result.n_orders < 8 or metrics["max_dd"] < -0.25:
        return None
    halves = np.array_split(stress.daily_returns, 2)
    stable = min(map(sharpe_from_returns, halves))
    if stable <= 0.0:
        return None
    return min(stable, sharpe_from_returns(stress.daily_returns))


def _aggregate(results: list[PathResult]) -> PathResult:
    total_days = sum(len(item.daily_returns) for item in results)
    exposure = sum(item.invested_fraction * len(item.daily_returns) for item in results) / total_days
    return PathResult(
        np.concatenate([item.daily_returns for item in results]),
        sum(item.turnover for item in results), sum(item.n_orders for item in results), exposure,
    )


def _sharpe_delta_interval(pair: list[tuple[np.ndarray, np.ndarray]]) -> list[float]:
    """Paired 5-date block bootstrap within each fold, deterministic for reports."""
    rng = np.random.default_rng(20261209)
    samples = np.empty(1000)
    for i in range(len(samples)):
        policy_samples, base_samples = [], []
        for policy, baseline in pair:
            count = len(policy)
            starts = rng.integers(0, count, size=(count + 4) // 5)
            idx = ((starts[:, None] + np.arange(5)) % count).ravel()[:count]
            policy_samples.append(policy[idx])
            base_samples.append(baseline[idx])
        samples[i] = sharpe_from_returns(np.concatenate(policy_samples)) - sharpe_from_returns(
            np.concatenate(base_samples)
        )
    return np.quantile(samples, [0.025, 0.975]).tolist()


def run_policy_benchmark(
    data_dir: Path, symbols: tuple[str, ...], *, first_test: str, as_of: str,
    history_from: str = "2023-01-01",
) -> dict:
    history_start = pd.Timestamp(history_from)
    start = pd.Timestamp(first_test)
    end_exclusive = pd.Timestamp(as_of) + pd.Timedelta(days=1)
    if not history_start < start < end_exclusive:
        raise ValueError("dates must satisfy history_from < first_test <= as_of")
    daily = load_daily_panel(data_dir, symbols).loc[history_start : end_exclusive - pd.Timedelta(days=1)]
    panel = prepare_learning_panel(daily)
    fixed = _fixed_policies(panel)
    folds = []
    ordinary: dict[str, list[PathResult]] = {name: [] for name in (*BASELINES, "selected")}
    stressed: dict[str, list[PathResult]] = {name: [] for name in ordinary}

    while start < end_exclusive:
        end = min(start + pd.DateOffset(months=FOLD_MONTHS), end_exclusive)
        val_start = start - pd.DateOffset(months=VALIDATION_MONTHS)
        train, validation, test = split_masks(panel, val_start, start, end)
        if train.sum() < 200 or validation.sum() < 60 or test.sum() < 60:
            start = end
            continue
        models = _fit_models(panel, train)
        scores = {}
        for name in CANDIDATES:
            plan = _allocations(name, panel, validation, fixed, models)
            outcomes = panel.returns[validation]
            base = simulate(plan, outcomes, fee_bps=FEE_BPS)
            stress = simulate(plan, outcomes, fee_bps=STRESS_BPS)
            scores[name] = _validation_rank(base, stress)
        admitted = [name for name in CANDIDATES if scores[name] is not None]
        selected = max(admitted, key=scores.__getitem__) if admitted else "cash"

        fold = {
            "test_start": str(panel.dates[test][0].date()),
            "test_end": str(panel.realized_dates[test][-1].date()),
            "training_dates": int(train.sum()),
            "validation_dates": int(validation.sum()),
            "selected": selected,
            "validation_ranks": scores,
            "test": {},
            "test_stress": {},
        }
        for name in ordinary:
            policy = selected if name == "selected" else name
            plan = _allocations(policy, panel, test, fixed, models)
            results = simulate(plan, panel.returns[test], fee_bps=FEE_BPS)
            stress = simulate(plan, panel.returns[test], fee_bps=STRESS_BPS)
            ordinary[name].append(results)
            stressed[name].append(stress)
            fold["test"][name] = results.metrics()
            fold["test_stress"][name] = stress.metrics()
        folds.append(fold)
        start = end
    if not folds:
        raise ValueError("No complete chronological folds with sufficient dates")

    metrics = {name: _aggregate(paths).metrics() for name, paths in ordinary.items()}
    stress_metrics = {name: _aggregate(paths).metrics() for name, paths in stressed.items()}
    confidence = {}
    for name in BASELINES:
        paths = zip(ordinary["selected"], ordinary[name], strict=True)
        pair = [(selected.daily_returns, comparator.daily_returns) for selected, comparator in paths]
        confidence[name] = _sharpe_delta_interval(pair)
    return {
        "symbols": list(symbols),
        "archive_from": str(daily.index[0].date()),
        "archive_to": str(daily.index[-1].date()),
        "protocol": {
            "data": "common MOEX calendar dates from synchronized 10-minute raw quotes",
            "execution": "previous date close signal, next common open fill, long/cash",
            "cost_bps_per_side": FEE_BPS,
            "stress_cost_bps_per_side": STRESS_BPS,
            "sharpe_periods_per_year": 252,
            "sharpe_risk_free_rate": 0.0,
            "selection": "minimum of both validation half-Sharpes and total Sharpe under stress costs; positive ordinary return, eight orders and drawdown below 25%; otherwise cash",
            "split": "expanding fit then disjoint six-month validation and test; outcomes ending on boundaries excluded",
            "sharpe_ci": "paired circular 5-date blocks within each test fold, 1000 bootstrap samples",
        },
        "folds": folds,
        "oos": metrics,
        "oos_stress": stress_metrics,
        "oos_sharpe_delta_ci_95": confidence,
        "all_pairwise_sharpe_delta_intervals_positive": all(bounds[0] > 0 for bounds in confidence.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--tickers", nargs="+", default=SYMBOLS)
    parser.add_argument("--history-from", default="2023-01-01")
    parser.add_argument("--first-test", default="2025-01-01")
    parser.add_argument("--as-of", required=True, help="Last completed Moscow calendar date included")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    symbols = tuple(dict.fromkeys(symbol.upper() for symbol in args.tickers))
    if not symbols or any(not symbol.isascii() or not symbol.isalnum() for symbol in symbols):
        parser.error("tickers must be alphanumeric MOEX symbols")
    report = run_policy_benchmark(
        args.data_dir, symbols, first_test=args.first_test, as_of=args.as_of, history_from=args.history_from,
    )
    body = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(body + "\n", encoding="utf-8")
    print(body)


if __name__ == "__main__":
    main()
