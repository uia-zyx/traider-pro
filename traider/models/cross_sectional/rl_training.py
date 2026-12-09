"""One offline fitted-Q policy for a joint long-only equity portfolio."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn

from traider.eval.metrics import summarize_equity_path
from traider.models.cross_sectional.dataset import DailyPanel, RL_FEATURE_NAMES, load_panel
from traider.models.cross_sectional.portfolio import PortfolioConfig, PortfolioResult, simulate_portfolio

MODEL_VERSION = 2
SEED = 271
STRIDE = 5
WARMUP = 120
GAMMA = 0.60
DOWNSIDE_PENALTY = 0.50
EXPOSURE_PENALTY = 0.10
ACTION_NAMES = ("cash", "defensive", "momentum", "breakout", "reversal", "money_flow")
EXPOSURE = np.array([0.0, 0.45, 0.90, 0.85, 0.70, 0.75])
N_ACTIONS = len(ACTION_NAMES)
HIDDEN_WIDTHS = (48, 24)
BASE_CONFIG = PortfolioConfig(
    top_k=6, max_weight=1 / 6, rebalance_every=STRIDE, carry_halts=True,
)


def _log(event: str, **fields: object) -> None:
    details = ", ".join(f"{key}={value}" for key, value in fields.items())
    print(f"Портфельный RL · {event} · {details}", flush=True)


def _split(dates: pd.DatetimeIndex) -> tuple[int, int]:
    if dates.has_duplicates or not dates.is_monotonic_increasing or len(dates) < 730:
        raise ValueError("Портфельному RL нужны не менее 730 упорядоченных дневных сессий")
    test = int(dates.searchsorted(dates[-1] - pd.DateOffset(years=1)))
    val = int(dates.searchsorted(dates[test] - pd.DateOffset(months=6)))
    if val - WARMUP < 200 or test - val < 100 or len(dates) - test < 200:
        raise ValueError("Недостаточно данных для обучения, шести месяцев валидации и годового теста")
    return val, test


def _ranks(values: np.ndarray) -> np.ndarray:
    ranked = pd.DataFrame(values).rank(axis=1, pct=True).to_numpy()
    return np.where(np.isfinite(ranked), ranked - 0.5, 0.0)


def _portfolios(panel: DailyPanel) -> tuple[np.ndarray, np.ndarray]:
    """Close-time candidate scores and Q-state features shared by all assets."""
    x = panel.x
    if x.shape[-1] != len(RL_FEATURE_NAMES):
        raise ValueError("unexpected RL indicator schema")
    columns = {name: x[..., i] for i, name in enumerate(RL_FEATURE_NAMES)}

    def factor(weights: dict[str, float]) -> np.ndarray:
        return sum(weight * _ranks(columns[name]) for name, weight in weights.items())

    available = np.isfinite(panel.close) & (panel.close > 0) & np.isfinite(columns["log_liquidity_20"])
    factors = np.stack([
        np.full_like(panel.open, np.nan),
        factor({"lower_semivolatility_20": -0.5, "drawdown_120": 0.3, "log_liquidity_20": 0.2}),
        factor({"return_20": 0.45, "return_60": 0.35, "ema_spread_20_50": 0.20}),
        factor({"donchian_position_55": 0.40, "macd_histogram": 0.35, "directional_movement_14": 0.25}),
        factor({"return_5": -0.45, "rsi_14": -0.35, "bollinger_position_20": -0.20}),
        factor({"money_flow_14": 0.40, "signed_turnover_20": 0.35, "turnover_surge_5_20": 0.25}),
    ], axis=1)
    factors = np.where(available[:, None, :], factors, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        center = np.nanmedian(x, axis=1)
        dispersion = np.nanstd(x, axis=1)
        order = np.argsort(-factors, axis=-1, kind="stable")[..., :BASE_CONFIG.top_k]
        date_rows = np.arange(len(x))[:, None, None]
        members = x[date_rows, order]
        selected_scores = np.take_along_axis(factors, order, axis=-1)
        sleeve = np.nanmean(np.where(np.isfinite(selected_scores)[..., None], members, np.nan), axis=2)
    market = np.concatenate((center, dispersion), axis=-1)
    return factors, np.concatenate((np.repeat(market[:, None], N_ACTIONS, axis=1), sleeve), axis=-1)


def _scale_states(raw: np.ndarray, val: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    calibration = raw[WARMUP:val].reshape(-1, raw.shape[-1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        q25, center, q75 = np.nanpercentile(calibration, [25, 50, 75], axis=0)
    center = np.nan_to_num(center, nan=0.0)
    scale = np.maximum(np.nan_to_num(q75 - q25, nan=0.0), 1e-4)
    values = np.nan_to_num(np.clip((raw - center) / scale, -6.0, 6.0), nan=0.0)
    return values.astype(np.float32), center, scale


def _simulate(
    panel: DailyPanel,
    dates: slice,
    scores: np.ndarray,
    exposure: np.ndarray,
    tickers: list[str],
    *,
    config: PortfolioConfig = BASE_CONFIG,
) -> PortfolioResult:
    return simulate_portfolio(
        scores, panel.open[dates], panel.close[dates], panel.dates[dates], config=config,
        exposure_scale=exposure, tickers=tickers,
    )


def _transition_rewards(
    panel: DailyPanel, candidates: np.ndarray, decisions: np.ndarray, tickers: list[str],
) -> np.ndarray:
    """Counterfactual open-to-open net log returns, in percentage points."""
    rewards = np.empty((len(decisions), N_ACTIONS, N_ACTIONS), dtype=np.float32)
    config = replace(BASE_CONFIG, reserve_exit_cost=False)
    block_length = 2 * STRIDE + 2
    for i, day in enumerate(decisions):
        period = slice(day - STRIDE, day + STRIDE + 2)
        scores = np.full((block_length, len(tickers)), np.nan)
        exposure = np.zeros(block_length)
        for previous in range(N_ACTIONS):
            scores[0] = candidates[day - STRIDE, previous]
            exposure[0] = EXPOSURE[previous]
            for action in range(N_ACTIONS):
                scores[STRIDE] = candidates[day, action]
                exposure[STRIDE] = EXPOSURE[action]
                result = _simulate(panel, period, scores, exposure, tickers, config=config)
                log_return = 100.0 * np.log(result.open_equity[-1] / result.open_equity[STRIDE + 1])
                rewards[i, previous, action] = log_return
    return rewards


def _q_inputs(states: np.ndarray) -> torch.Tensor:
    """[date, previous action, proposed action, state and action features]."""
    days, actions, features = states.shape
    eye = np.eye(actions, dtype=np.float32)
    return torch.from_numpy(np.concatenate((
        np.broadcast_to(states[:, None], (days, actions, actions, features)),
        np.broadcast_to(eye[None, :, None], (days, actions, actions, actions)),
        np.broadcast_to(eye[None, None, :], (days, actions, actions, actions)),
    ), axis=-1))


def _fit_q(
    states: np.ndarray, decisions: np.ndarray, net_returns: np.ndarray, epochs: int, *,
    gamma: float = GAMMA, downside_penalty: float = DOWNSIDE_PENALTY,
) -> tuple[nn.Module, list[float]]:
    inputs = _q_inputs(states[decisions])
    future = _q_inputs(states[decisions + STRIDE])
    n_features = inputs.shape[-1]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        first, second = HIDDEN_WIDTHS
        model = nn.Sequential(
            nn.Linear(n_features, first), nn.SiLU(), nn.Linear(first, second), nn.SiLU(), nn.Linear(second, 1),
        )
    optimiser = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.03)
    sampler = torch.Generator().manual_seed(SEED)
    observed = torch.from_numpy(net_returns - downside_penalty * np.maximum(0.0, -net_returns))
    flat = inputs.flatten(0, 2)
    losses: list[float] = []
    with torch.no_grad():
        next_values = torch.zeros_like(observed)
    for epoch in range(epochs):
        with torch.no_grad():
            # After action a, the next state has a as its previous action.
            if epoch:
                continuation = model(future).squeeze(-1).amax(dim=-1)
                next_values = continuation[:, None, :].expand_as(observed)
            target = (observed + gamma * next_values).flatten()
        total = 0.0
        for batch in torch.randperm(len(flat), generator=sampler).split(256):
            optimiser.zero_grad()
            loss = nn.functional.smooth_l1_loss(model(flat[batch]).squeeze(-1), target[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimiser.step()
            total += float(loss.detach()) * len(batch)
        losses.append(total / len(flat))
        if (epoch + 1) % 6 == 0 or epoch == epochs - 1:
            _log("обновление Q-политики", epoch=epoch + 1, total=epochs, loss=round(losses[-1], 4))
    return model.eval(), losses


@torch.inference_mode()
def _policy(
    model: nn.Module, states: np.ndarray, candidates: np.ndarray, *, exposure_penalty: float = EXPOSURE_PENALTY,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    scores = np.full((len(states), candidates.shape[-1]), np.nan)
    exposure = np.zeros(len(states), dtype=np.float64)
    previous = 0
    actions: list[int] = []
    # The last close cannot be filled inside this evaluation period.
    for day in range(0, len(states) - 1, STRIDE):
        inputs = _q_inputs(states[day:day + 1])[0, previous]
        # Demand a higher expected advantage from taking more market exposure.
        values = model(inputs).squeeze(-1).numpy() - exposure_penalty * EXPOSURE
        valid = np.isfinite(candidates[day]).any(axis=-1)
        valid[0] = True
        chosen = int(np.argmax(np.where(valid & np.isfinite(values), values, -np.inf)))
        scores[day] = candidates[day, chosen]
        exposure[day] = EXPOSURE[chosen]
        previous = chosen
        actions.append(chosen)
    return scores, exposure, actions


def _validation_windows(result: PortfolioResult) -> list[dict[str, Any]]:
    output = []
    marks = np.column_stack((result.open_equity, result.post_open_equity, result.equity))
    days = np.asarray(result.dates, dtype="datetime64[D]").astype(np.int64)
    for indices in np.array_split(np.arange(len(result.dates)), 3):
        first, last = int(indices[0]), int(indices[-1])
        before = result.initial_capital if first == 0 else float(result.equity[first - 1])
        metrics = summarize_equity_path(
            marks[indices].ravel(), times=np.repeat(days[indices], 3) * 86400, initial_capital=before,
        )
        output.append({
            "start": result.dates[first], "end": result.dates[last],
            **{key: metrics[key] for key in ("ret", "sharpe", "max_dd", "n_days")},
            "invested_sessions": int((result.weights[indices].sum(axis=1) > 1e-8).sum()),
        })
    return output


def _coverage(
    panel: DailyPanel, candidates: np.ndarray, period: slice, tickers: list[str], result: PortfolioResult,
) -> dict[str, dict[str, Any]]:
    opportunities = np.isfinite(candidates[period][:-1:STRIDE]).any(axis=1)
    return {
        ticker: {
            **panel.coverage.get(ticker, {}),
            "evaluated_rebalances": int(opportunities[:, i].sum()),
            "invested_sessions": int((result.weights[:, i] > 1e-8).sum()),
            "mean_weight": float(result.weights[:, i].mean()),
            "max_weight": float(result.weights[:, i].max()),
        }
        for i, ticker in enumerate(tickers)
    }


def train_portfolio_rl(
    tickers: list[str], data_dir: Path, artifact_dir: Path, *, epochs: int = 24, end: str | None = None,
) -> dict[str, Any]:
    """Fit one fresh Q model on the jointly selected stocks and freeze it before evaluation."""
    if not 15 <= len(tickers) <= 30 or len(set(tickers)) != len(tickers):
        raise ValueError("Выберите от 15 до 30 уникальных акций")
    if type(epochs) is not int or not 6 <= epochs <= 100:
        raise ValueError("Количество эпох должно быть целым числом от 6 до 100")

    _log("загрузка данных", tickers=len(tickers))
    panel = load_panel(tickers, data_dir, end=end, technical_indicators=True)
    val, test = _split(panel.dates)
    candidates, raw_states = _portfolios(panel)
    # Simulated reward ends at the next rebalance open and must mature before validation.
    decisions = np.arange(WARMUP + STRIDE, val - STRIDE - 1, 2, dtype=int)
    states, center, scale = _scale_states(raw_states, val)
    _log("контрфактические переходы", training_dates=len(decisions), actions=N_ACTIONS)
    net_returns = _transition_rewards(panel, candidates, decisions, tickers)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(previous_threads, 2))
        model, losses = _fit_q(states, decisions, net_returns, epochs)
    finally:
        torch.set_num_threads(previous_threads)

    validation_period = slice(val, test)
    val_scores, val_exposure, val_actions = _policy(model, states[validation_period], candidates[validation_period])
    validation_result = _simulate(panel, validation_period, val_scores, val_exposure, tickers)
    validation = validation_result.to_metrics()
    validation["windows"] = _validation_windows(validation_result)
    validation["action_counts"] = {ACTION_NAMES[action]: count for action, count in Counter(val_actions).items()}
    validation["selection_eligible"] = bool(
        validation["sharpe"] > 0 and validation["ret"] > 0 and validation["average_exposure"] >= 0.1
    )

    period = slice(test, len(panel.dates))
    _log("отложенный тест за год", start=panel.dates[test].date(), end=panel.dates[-1].date())
    scores, exposure, actions = _policy(model, states[period], candidates[period])
    result = _simulate(panel, period, scores, exposure, tickers)
    holdout = result.to_metrics()
    holdout["action_counts"] = {ACTION_NAMES[action]: count for action, count in Counter(actions).items()}
    full_exposure = np.ones(len(scores))
    equal_weight = np.zeros_like(scores)
    equal = replace(BASE_CONFIG, top_k=len(tickers), max_weight=1 / len(tickers))
    benchmarks = {
        "cash": _simulate(panel, period, np.full_like(scores, np.nan), full_exposure, tickers).to_metrics(),
        "buy_hold": _simulate(panel, period, equal_weight, full_exposure, tickers,
                              config=replace(equal, rebalance_every=10_000)).to_metrics(),
        "momentum": _simulate(panel, period, candidates[period, 2], full_exposure, tickers).to_metrics(),
        "equal_weight_matched": _simulate(panel, period, equal_weight, exposure, tickers, config=equal).to_metrics(),
    }
    stress = replace(BASE_CONFIG, fee_bps=BASE_CONFIG.fee_bps * 2, slippage_bps=BASE_CONFIG.slippage_bps * 2)
    stress_test = _simulate(panel, period, scores, exposure, tickers, config=stress).to_metrics()
    rejected = []
    if not validation["selection_eligible"]:
        rejected.append("Политика не прошла заранее заданный порог валидации")
    if holdout["ret"] <= 0 or holdout["sharpe"] <= max(item["sharpe"] for item in benchmarks.values()):
        rejected.append("На отложенном тесте политика не превзошла базовые стратегии")
    if stress_test["ret"] <= 0:
        rejected.append("Доходность при удвоенных издержках не положительна")
    year = holdout.get("trailing_year")
    if year is None:
        rejected.append("Недостаточно данных для годового измерения")

    date_label = lambda i: panel.dates[i].date().isoformat()
    protocol = {
        "algorithm": "offline_fitted_q_portfolio",
        "policy": "single_shared_model_for_all_selected_assets",
        "ticker_checkpoints": 0,
        "seed": SEED,
        "initialization": "random_weights_without_pretraining",
        "feature_names": list(RL_FEATURE_NAMES),
        "state": "market_indicator_medians_dispersions_and_candidate_slate_indicator_means",
        "actions": dict(zip(ACTION_NAMES, EXPOSURE.tolist(), strict=True)),
        "train_start": date_label(int(decisions[0])), "train_end": date_label(int(decisions[-1])),
        "training_label_final_session": date_label(int(decisions[-1]) + STRIDE + 1),
        "validation_start": date_label(val), "validation_end": date_label(test - 1),
        "holdout_start": date_label(test), "holdout_end": date_label(-1),
        "counterfactual_transition_count": int(net_returns.size),
        "reward": "next_open_to_next_rebalance_open net log return with downside penalty",
        "gamma": GAMMA, "downside_penalty": DOWNSIDE_PENALTY,
        "exposure_penalty_pct_points": EXPOSURE_PENALTY,
        "execution": "next_open", "calendar": "moex_weekdays", "sizing": "long_only_cash",
        "price_basis": "archived_or_moex_ohlcv_without_dividends",
        "portfolio": asdict(BASE_CONFIG), "selection": "fixed_architecture_and_final_epoch",
        "holdout_policy_evaluations": 1,
        "sharpe_target": [5.0, 10.0], "year_return_target": 5.0,
        "sharpe_target_met": holdout["sharpe"] >= 5.0,
        "year_target_met": bool(year and year["ret"] > 5.0 and abs(year["max_dd"]) < 1e-12),
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = artifact_dir / "portfolio-rl.pt"
    temporary = checkpoint.with_suffix(".tmp")
    torch.save({
        "model_version": MODEL_VERSION, "model_state_dict": model.state_dict(),
        "network_config": {"inputs": int(model[0].in_features), "hidden_widths": list(HIDDEN_WIDTHS), "activation": "silu"},
        "tickers": tickers, "center": center.tolist(), "scale": scale.tolist(), "protocol": protocol,
    }, temporary)
    temporary.replace(checkpoint)
    return {
        "ok": True, "model_version": MODEL_VERSION, "status": "rejected" if rejected else "research_candidate",
        "live_eligible": False, "rejection_reasons": rejected, "tickers": tickers,
        "coverage": panel.coverage, "asset_coverage": _coverage(panel, candidates, period, tickers, result),
        "epochs": epochs, "checkpoint": str(checkpoint), "training_loss": losses,
        "validation": validation, "holdout": holdout, "benchmarks": benchmarks, "stress_test": stress_test,
        "equity": [{"date": day, "equity": float(value)} for day, value in zip(result.dates, result.equity, strict=True)],
        "protocol": protocol,
    }
