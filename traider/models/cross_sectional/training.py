"""Fit and validate the cross-sectional MOEX model before its sealed annual test."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
import torch

from traider.eval.metrics import sharpe_from_returns
from traider.models.cross_sectional.dataset import FEATURE_NAMES, HORIZONS, DailyPanel, load_panel
from traider.models.cross_sectional.network import fit_network, predict_network
from traider.models.cross_sectional.portfolio import PortfolioConfig, PortfolioResult, simulate_portfolio

TARGET_SHARPE = 5.0
TARGET_RETURN = 5.0


@dataclass(frozen=True)
class EvaluationSplit:
    train: np.ndarray
    validation: slice
    holdout: slice


def time_split(dates: pd.DatetimeIndex) -> EvaluationSplit:
    if len(dates) < 730 or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Нужно минимум 730 последовательных дневных сессий без дубликатов")
    holdout_start = int(dates.searchsorted(dates[-1] - pd.DateOffset(years=1)))
    validation_start = int(dates.searchsorted(dates[holdout_start] - pd.DateOffset(months=7)))
    train = np.zeros(len(dates), dtype=bool)
    # A decision at t can have an exit label at t+1+h. All label prices
    # must precede the first validation session.
    train[120:validation_start - 1 - max(HORIZONS)] = True
    if train.sum() < 200 or holdout_start - validation_start < 105 or len(dates) - holdout_start < 200:
        raise ValueError("Недостаточно сессий после прогрева и разделения на обучение, валидацию и тест")
    return EvaluationSplit(train, slice(validation_start, holdout_start), slice(holdout_start, len(dates)))


def _simulate(
    panel: DailyPanel, scores: np.ndarray, period: slice, config: PortfolioConfig,
    tickers: list[str],
) -> PortfolioResult:
    return simulate_portfolio(
        scores[period], panel.open[period], panel.close[period], panel.dates[period],
        config=config, market_breadth=panel.breadth[period], tickers=tickers,
    )


def _blend_scores(neural: np.ndarray, momentum: np.ndarray, momentum_weight: float) -> np.ndarray:
    if momentum_weight == 0:
        return neural
    ranked = pd.DataFrame(neural).rank(axis=1, pct=True).to_numpy() - 0.5
    blended = (1 - momentum_weight) * ranked + momentum_weight * momentum[:len(neural)]
    return np.where(np.isfinite(blended), blended, ranked)


def _validation_score(metrics: dict, result: PortfolioResult) -> tuple[float, list[float]]:
    previous = np.r_[result.equity[0], result.equity[:-1]]
    returns = np.divide(result.equity, previous, out=np.ones_like(previous), where=previous > 0) - 1
    window_scores = [sharpe_from_returns(chunk) for chunk in np.array_split(returns, 3)]
    # Reduce sensitivity to one extraordinary window and to high turnover.
    robust = 0.5 * float(metrics["sharpe"]) + 0.5 * median(window_scores)
    robust += 2.0 * float(metrics["max_dd"])
    return robust, window_scores


def _report_progress(event: str, **fields: object) -> None:
    print("Кросс-секционная модель · " + event + " · " + ", ".join(f"{key}={value}" for key, value in fields.items()), flush=True)


def train_cross_sectional(
    tickers: list[str], data_dir: Path, artifact_dir: Path, *, epochs: int = 24, end: str | None = None,
) -> dict:
    if not 15 <= len(tickers) <= 30 or len(set(tickers)) != len(tickers):
        raise ValueError("Выберите от 15 до 30 уникальных акций")
    if type(epochs) is not int or not 6 <= epochs <= 100:
        raise ValueError("Количество эпох должно быть целым числом от 6 до 100")

    _report_progress("загрузка данных", tickers=len(tickers))
    panel = load_panel(tickers, data_dir, end=end)
    split = time_split(panel.dates)
    # The model sees only the prefix through the latest allowed labels. The
    # complete history is first used for inference, with steps ordered by time.
    stop = split.validation.start
    _report_progress("обучение", sessions=int(split.train.sum()), epochs=epochs)
    model = fit_network(panel.x[:stop], panel.y[:stop], split.train[:stop], seed=27, epochs=epochs)
    val_stop = split.validation.stop
    val_scores = predict_network(model, panel.x[:val_stop])
    base_cfg = PortfolioConfig(reserve_exit_cost=True, carry_halts=True)
    candidates: list[dict] = []
    eligible_configs: list[tuple[float, PortfolioConfig, float]] = []
    _report_progress("подбор портфеля", sessions=split.holdout.start - stop)
    val_blends = {weight: _blend_scores(val_scores, panel.momentum, weight) for weight in (0.0, 0.35)}
    for (weight, blended), count, stride, breadth in product(
        val_blends.items(), (4, 7), (3, 5, 10), (None, 0.45, 0.60),
    ):
        config = replace(
            base_cfg, top_k=count, max_weight=1 / count,
            min_market_breadth=breadth, rebalance_every=stride,
        )
        result = _simulate(panel, blended, split.validation, config, tickers)
        metrics = result.to_metrics()
        objective, windows = _validation_score(metrics, result)
        candidates.append({
            "config": asdict(config), "momentum_weight": weight, "metrics": metrics, "window_sharpes": windows,
            "objective": objective,
        })
        if result.n_orders >= 6:
            eligible_configs.append((objective, config, weight))
    if eligible_configs:
        _, selected, weight = max(eligible_configs, key=lambda item: item[0])
    else:
        selected = replace(base_cfg, top_k=7, max_weight=1 / 7, rebalance_every=5)
        weight = 0.0
    validation = _simulate(panel, val_blends[weight], split.validation, selected, tickers).to_metrics()

    # Lock both architecture and trading policy before computing holdout predictions.
    _report_progress("отложенный тест", start=panel.dates[split.holdout.start].date())
    scores = predict_network(model, panel.x)
    if not np.allclose(scores[:val_stop], val_scores, equal_nan=True, atol=1e-5, rtol=1e-5):
        raise RuntimeError("Инференс изменил прошлые сигналы после добавления будущих сессий")
    scores = _blend_scores(scores, panel.momentum, weight)
    holdout_result = _simulate(panel, scores, split.holdout, selected, tickers)
    holdout = holdout_result.to_metrics()
    momentum_cfg = replace(base_cfg, top_k=7, max_weight=1 / 7, rebalance_every=5)
    buy_hold_cfg = replace(base_cfg, top_k=len(tickers), max_weight=1 / len(tickers), rebalance_every=10_000)
    holdout_benchmarks = {
        "buy_hold": _simulate(panel, np.zeros_like(scores), split.holdout, buy_hold_cfg, tickers).to_metrics(),
        "momentum": _simulate(panel, panel.momentum, split.holdout, momentum_cfg, tickers).to_metrics(),
        "momentum_matched": _simulate(panel, panel.momentum, split.holdout, selected, tickers).to_metrics(),
        "cash": _simulate(panel, np.full_like(scores, np.nan), split.holdout, base_cfg, tickers).to_metrics(),
    }
    stress = replace(selected, fee_bps=selected.fee_bps * 2, slippage_bps=selected.slippage_bps * 2)
    stress_test = _simulate(panel, scores, split.holdout, stress, tickers).to_metrics()
    best_benchmark = max(item["sharpe"] for item in holdout_benchmarks.values())
    rejection = []
    if validation["ret"] <= 0 or validation["sharpe"] <= 0:
        rejection.append("Доходность или Sharpe на валидации не положительны")
    if holdout["ret"] <= 0 or holdout["sharpe"] <= best_benchmark:
        rejection.append("На отложенном тесте модель уступает порогу сравнения с базовыми стратегиями")
    if stress_test["ret"] <= 0:
        rejection.append("При удвоенных издержках доходность не положительна")
    if not holdout.get("trailing_year"):
        rejection.append("Недостаточно покрытия для проверяемого годового результата")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    path = artifact_dir / "cross-sectional.pt"
    partial = path.with_suffix(".tmp")
    torch.save({
        "model_config": model.get_config(), "state_dict": model.state_dict(),
        "features": list(FEATURE_NAMES), "horizons": list(HORIZONS), "tickers": tickers,
        "portfolio": asdict(selected), "momentum_weight": weight,
        "train_end": panel.dates[np.flatnonzero(split.train)[-1]].date().isoformat(),
        "live_eligible": False,
    }, partial)
    partial.replace(path)
    year = holdout.get("trailing_year")
    return {
        "ok": True, "status": "rejected" if rejection else "research_candidate",
        "live_eligible": False, "rejection_reasons": rejection,
        "tickers": tickers, "coverage": panel.coverage, "epochs": epochs, "checkpoint": str(path),
        "validation": validation, "validation_candidates": candidates, "holdout": holdout,
        "benchmarks": holdout_benchmarks, "stress_test": stress_test,
        "equity": [
            {"date": pd.Timestamp(day).date().isoformat(), "equity": float(value)}
            for day, value in zip(holdout_result.dates, holdout_result.equity, strict=True)
        ],
        "protocol": {
            "train_start": panel.dates[np.flatnonzero(split.train)[0]].date().isoformat(),
            "train_end": panel.dates[np.flatnonzero(split.train)[-1]].date().isoformat(),
            "training_label_final_session": panel.dates[stop - 1].date().isoformat(),
            "horizons": list(HORIZONS), "calendar": "moex_weekdays", "execution": "next_open", "sizing": "long_only_cash",
            "price_basis": "archived_or_moex_ohlcv_without_dividends",
            "portfolio": asdict(selected), "momentum_weight": weight, "holdout_policy_evaluations": 1,
            "sharpe_target": [TARGET_SHARPE, 10.0], "year_return_target": TARGET_RETURN,
            "sharpe_target_met": bool(holdout["sharpe"] >= TARGET_SHARPE),
            "year_target_met": bool(year and year["ret"] > TARGET_RETURN and abs(year["max_dd"]) < 1e-12),
        },
    }
