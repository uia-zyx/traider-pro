"""Deterministic policy evaluation and trading-day validation diagnostics."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from traider.eval.metrics import (
    daily_equity_returns,
    sharpe_from_returns,
    summarize_equity_path,
    trailing_year_performance,
)
from traider.rl.env import FLAT_ACTION, N_ACTIONS, SingleStockTradingEnv
from traider.rl.execution import bar_clock, execution_options

MIN_VALIDATION_DAYS = 20
MAX_VALIDATION_WINDOWS = 3


def make_eval_env(
    packed: dict[str, Any],
    *,
    leverage: float,
    initial_cash: float,
    execution: dict[str, float],
    cost_penalty: float = 0.0,
) -> SingleStockTradingEnv:
    _, days = bar_clock(packed["index"])
    return SingleStockTradingEnv(
        packed["features"],
        packed["open"],
        packed["close"],
        packed["volume"],
        leverage=leverage,
        cost_penalty=cost_penalty,
        initial_cash=initial_cash,
        episode_length=None,
        randomize_start=False,
        day_ids=days,
        seed=0,
        **execution,
    )


def evaluate_path(
    env: SingleStockTradingEnv,
    packed: dict[str, Any],
    choose_action: Callable[[np.ndarray, int], int],
) -> dict[str, Any]:
    """Evaluate next-open decisions with one execution model for all policies."""
    times, days = bar_clock(packed["index"])
    obs, _ = env.reset(options={"start": 0})
    initial = env.initial_cash
    equity = [initial]
    weights: list[float] = []
    n_orders = action_changes = signal_changes = 0
    fees_paid = overnight_paid = turnover = 0.0
    previous_signal = previous_fill = FLAT_ACTION
    terminated = truncated = False
    while not (terminated or truncated):
        action = choose_action(obs, len(equity) - 1)
        signal_changes += action != previous_signal
        previous_signal = action
        obs, _, terminated, truncated, info = env.step(action)
        orders = int(info["n_orders"])
        if orders:
            action_changes += action != previous_fill
            previous_fill = action
        fees_paid += float(info["fees"])
        overnight_paid += float(info["overnight_paid"])
        turnover += float(info["notional"]) / max(equity[-1], 1e-8)
        n_orders += orders
        equity.append(float(info["equity"]))
        weights.append(float(info["weight"]))

    traded_bars = len(equity) - 1
    if terminated:
        # A failed account stays at zero for the rest of the same evaluation window.
        padding = len(times) - len(equity)
        equity.extend([0.0] * padding)
        weights.extend([0.0] * padding)
    metrics = summarize_equity_path(equity, times=times, day_ids=days, initial_capital=initial)
    w = np.asarray(weights, dtype=np.float64)
    return {
        **metrics,
        "ok": True,
        "bankrupt": terminated,
        "trailing_year": trailing_year_performance(np.asarray(equity), days, initial_capital=initial),
        "bars": traded_bars,
        "n_trades": action_changes,
        "signal_changes": signal_changes,
        "n_orders": n_orders,
        "fees_paid": fees_paid,
        "overnight_paid": overnight_paid,
        "turnover": turnover,
        "mean_weight": float(w.mean()),
        "mean_abs_weight": float(np.abs(w).mean()),
        "equity": equity,
        "times": times.tolist(),
    }


def validation_metrics(
    equity: list[float], packed: dict[str, Any]
) -> dict[str, Any]:
    """Score stability across chronological, non-overlapping trading-day blocks."""
    times, days = bar_clock(packed["index"])
    last = np.flatnonzero(np.r_[days[:-1] != days[1:], True])
    day_returns = daily_equity_returns(np.asarray(equity), days, initial_capital=equity[0])
    # Skip a day with only the initial mark; no position could be held yet.
    if last[0] == 0:
        last = last[1:]
        day_returns = day_returns[1:]
    n_windows = min(MAX_VALIDATION_WINDOWS, len(day_returns) // MIN_VALIDATION_DAYS)
    windows: list[dict[str, Any]] = []
    if n_windows:
        for block in np.array_split(np.arange(len(day_returns)), n_windows):
            windows.append({
                "start": int(times[last[block[0]]]),
                "end": int(times[last[block[-1]]]),
                "n_days": int(block.size),
                "sharpe": sharpe_from_returns(day_returns[block]),
            })
    scores = np.asarray([window["sharpe"] for window in windows])
    return {
        "stability_sharpe": float(scores.mean() - scores.std()) if scores.size else None,
        "windows": windows,
    }


def benchmark_metrics(
    packed: dict[str, Any], initial_cash: float, execution: dict[str, float]
) -> dict[str, float]:
    """Cache the unlevered passive-long benchmark per data split and cost profile."""
    key = (initial_cash, tuple(sorted(execution.items())))
    cache = packed.setdefault("_benchmark_cache", {})
    if key not in cache:
        env = make_eval_env(packed, leverage=1.0, initial_cash=initial_cash, execution=execution)
        try:
            benchmark = evaluate_path(env, packed, lambda _obs, _step: N_ACTIONS - 1)
            cache[key] = {
                "benchmark_ret": benchmark["ret"],
                "benchmark_sharpe": benchmark["sharpe"],
                "cash_ret": 0.0,
                "cash_sharpe": 0.0,
            }
        finally:
            env.close()
    return cache[key]


def buy_and_hold_metrics(
    close: np.ndarray,
    times: list[int],
    *,
    leverage: float = 1.0,
    initial_cash: float = 1_000_000.0,
    day_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Simple leveraged long path (no fees) as a baseline."""
    c = np.asarray(close, dtype=np.float64)
    if len(c) < 2:
        return {"ret": 0.0, "ann_ret": 0.0, "max_dd": 0.0, "sharpe": 0.0}
    rets = np.diff(c) / np.clip(c[:-1], 1e-12, None)
    eq = [initial_cash]
    for r in rets:
        eq.append(eq[-1] * (1.0 + float(leverage) * float(r)))
    return summarize_equity_path(eq, times=times, day_ids=day_ids, initial_capital=initial_cash)


def make_eval_venv(
    packed: dict[str, Any],
    *,
    leverage: float,
    cost_penalty: float,
    initial_cash: float,
    vec_path: Path | None,
    execution: dict[str, float],
) -> VecNormalize:
    """Single deterministic walk-forward env wrapped with the training VecNormalize."""

    def make_env():
        return make_eval_env(
            packed,
            leverage=leverage,
            cost_penalty=cost_penalty,
            initial_cash=initial_cash,
            execution=execution,
        )

    venv = DummyVecEnv([make_env])
    if vec_path is not None and vec_path.exists():
        venv = VecNormalize.load(str(vec_path), venv)
    else:
        venv = VecNormalize(venv, norm_obs=False, norm_reward=False)
    venv.training = False
    venv.norm_reward = False
    return venv


def evaluate_pack(
    *,
    model,
    algo: str,
    venv: VecNormalize,
    packed: dict[str, Any],
    initial_cash: float = 1_000_000.0,
    split_name: str = "test",
    execution: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Walk a fixed pack from bar 0 with a loaded policy (deterministic actions)."""
    is_recurrent = algo.lower() == "rppo"
    lstm_states = None
    episode_starts = np.ones((1,), dtype=bool)

    def choose_action(raw_obs: np.ndarray, _step: int) -> int:
        nonlocal lstm_states
        obs = venv.normalize_obs(np.expand_dims(raw_obs, axis=0))
        if is_recurrent:
            action, lstm_states = model.predict(
                obs,
                state=lstm_states,
                episode_start=episode_starts,
                deterministic=True,
            )
            episode_starts[:] = False
        else:
            action, _state = model.predict(obs, deterministic=True)
        return int(np.clip(int(np.asarray(action).reshape(-1)[0]), 0, N_ACTIONS - 1))

    ev = evaluate_path(venv.venv.envs[0], packed, choose_action)
    return with_baselines(ev, packed, initial_cash, split_name, execution_options(execution))


def with_baselines(
    evaluated: dict[str, Any],
    packed: dict[str, Any],
    initial_cash: float,
    split: str,
    execution: dict[str, float],
) -> dict[str, Any]:
    _, days = bar_clock(packed["index"])
    bh = buy_and_hold_metrics(packed["close"], evaluated["times"], initial_cash=initial_cash, day_ids=days)
    return {
        **evaluated,
        "split": split,
        "execution": execution,
        "buy_hold_ret": bh["ret"],
        "buy_hold_ann_ret": bh["ann_ret"],
        **benchmark_metrics(packed, initial_cash, execution),
        **(validation_metrics(evaluated["equity"], packed) if split == "val" else {}),
    }


def leaderboard_row(
    ticker: str,
    run_id: str,
    *,
    agent: str,
    algo: str,
    seed: int,
    leverage: float,
) -> dict[str, Any]:
    """Initialize a candidate row, including when evaluation cannot complete."""
    return {
        "run_id": run_id,
        "ticker": ticker,
        "agent": agent,
        "algo": algo,
        "seed": seed,
        "leverage": leverage,
        "ok": False,
        "val_ok": False,
        "test_ok": False,
        "error": None,
        "policy": None,
        "val_ret": None,
        "val_sharpe": None,
        "val_buy_hold_ret": None,
        "val_n_trades": None,
        "val_max_dd": None,
        "ret": None,
        "ann_ret": None,
        "max_dd": None,
        "sharpe": None,
        "n_trades": None,
        "n_orders": None,
        "buy_hold_ret": None,
        "sim_dir": None,
    }


def validation_fields(report: dict[str, Any]) -> dict[str, Any]:
    """Leaderboard projection of a validation simulation."""
    return {
        "val_ok": bool(report.get("ok")),
        "val_bankrupt": bool(report.get("bankrupt")),
        "val_ret": report.get("ret"),
        "val_sharpe": report.get("sharpe"),
        "val_stability_sharpe": report.get("stability_sharpe"),
        "val_windows": report.get("windows", []),
        "val_buy_hold_ret": report.get("buy_hold_ret"),
        "val_benchmark_ret": report.get("benchmark_ret"),
        "val_benchmark_sharpe": report.get("benchmark_sharpe"),
        "val_n_trades": report.get("n_trades"),
        "val_n_orders": report.get("n_orders"),
        "val_max_dd": report.get("max_dd"),
        "val_sim_dir": report.get("out_dir"),
        "val_turnover": report.get("turnover"),
        "val_fees_paid": report.get("fees_paid"),
        "val_overnight_paid": report.get("overnight_paid"),
    }


def holdout_fields(report: dict[str, Any]) -> dict[str, Any]:
    """Leaderboard projection of the separately evaluated frozen holdout."""
    return {
        **{key: report.get(key) for key in (
            "ok", "ret", "ann_ret", "max_dd", "sharpe", "n_trades", "n_orders",
            "buy_hold_ret", "benchmark_ret", "benchmark_sharpe", "bankrupt", "error",
            "turnover", "fees_paid", "overnight_paid", "trailing_year",
        )},
        "test_ok": bool(report.get("ok")),
        "sim_dir": report.get("out_dir"),
    }
