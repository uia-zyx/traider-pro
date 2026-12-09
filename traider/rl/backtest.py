"""Validation / holdout evaluation for SB3 single-ticker policies."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from traider.eval.metrics import summarize_equity_path
from traider.rl.algorithms import algo_class
from traider.rl.env import ACTION_TO_EXPOSURE, FLAT_ACTION, SingleStockTradingEnv
from traider.rl.features import prepare_rl_packs

logger = logging.getLogger(__name__)

_SPLIT_KEYS = {"val": "val", "validation": "val", "test": "test", "holdout": "test"}

def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def buy_and_hold_metrics(
    close: np.ndarray,
    times: list[int],
    *,
    leverage: float = 1.0,
    initial_cash: float = 1_000_000.0,
) -> dict[str, Any]:
    """Simple leveraged long path (no fees) as a baseline."""
    c = np.asarray(close, dtype=np.float64)
    if len(c) < 2:
        return {"ret": 0.0, "ann_ret": 0.0, "max_dd": 0.0, "sharpe": 0.0}
    rets = np.diff(c) / np.clip(c[:-1], 1e-12, None)
    eq = [initial_cash]
    for r in rets:
        eq.append(eq[-1] * (1.0 + float(leverage) * float(r)))
    return summarize_equity_path(eq, times=times[: len(eq)], initial_capital=initial_cash)


def _eval_venv(
    packed: dict[str, Any],
    *,
    leverage: float,
    cost_penalty: float,
    initial_cash: float,
    vec_path: Path | None,
) -> VecNormalize:
    """Single deterministic walk-forward env wrapped with the training VecNormalize."""

    def make_env():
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
            seed=0,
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
) -> dict[str, Any]:
    """Walk a fixed pack from bar 0 with a loaded policy (deterministic actions)."""
    base_env: SingleStockTradingEnv = venv.venv.envs[0]
    raw_obs, _info = base_env.reset(options={"start": 0})
    obs = venv.normalize_obs(np.expand_dims(raw_obs, axis=0))

    idx = packed["index"]
    equity = [initial_cash]
    times = [int(pd.Timestamp(idx[0]).timestamp())]
    action_changes = 0
    n_orders = 0
    prev_action = FLAT_ACTION
    weights: list[float] = []
    is_recurrent = algo.lower() == "rppo"
    lstm_states = None
    episode_starts = np.ones((1,), dtype=bool)

    done = False
    while not done:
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

        act_i = int(np.clip(int(np.asarray(action).reshape(-1)[0]), 0, len(ACTION_TO_EXPOSURE) - 1))
        if act_i != prev_action:
            action_changes += 1
        prev_action = act_i

        raw_obs, _reward, terminated, truncated, info = base_env.step(act_i)
        done = bool(terminated or truncated)
        obs = venv.normalize_obs(np.expand_dims(raw_obs, axis=0))
        equity.append(float(info["equity"]))
        n_orders += int(info.get("n_orders") or 0)
        weights.append(float(info.get("weight") or 0.0))
        t_i = min(int(info["t"]), len(idx) - 1)
        times.append(int(pd.Timestamp(idx[t_i]).timestamp()))

    metrics = summarize_equity_path(equity, times=times, initial_capital=initial_cash)
    # Baseline over exactly the bars the policy was marked on.
    bh = buy_and_hold_metrics(
        packed["close"][: len(equity)], times, leverage=1.0, initial_cash=initial_cash
    )
    w = np.asarray(weights, dtype=np.float64)
    return {
        "ok": True,
        "split": split_name,
        "n_trades": action_changes,
        "n_orders": n_orders,
        "mean_weight": float(w.mean()) if w.size else 0.0,
        "mean_abs_weight": float(np.abs(w).mean()) if w.size else 0.0,
        "bars": len(equity) - 1,
        "buy_hold_ret": bh.get("ret"),
        "buy_hold_ann_ret": bh.get("ann_ret"),
        "equity": equity,
        "times": times,
        **metrics,
    }


def _first_set(*values: Any, default: Any) -> Any:
    """First value that is not None (so 0 / 0.0 are respected)."""
    return next((v for v in values if v is not None), default)


def backtest_policy(
    *,
    policy_path: str | Path,
    data_dir: str | Path,
    out_dir: str | Path | None = None,
    ticker: str | None = None,
    lookback_days: int | None = None,
    interval_minutes: int | None = None,
    holdout_months: int | None = None,
    val_months: int | None = None,
    leverage: float | None = None,
    cost_penalty: float | None = None,
    initial_cash: float = 1_000_000.0,
    split: str = "test",
    use_alpha: bool | None = None,
    packs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a saved policy on ``val`` or ``test``; unset args come from its meta.

    Pass ``packs`` (from ``prepare_rl_packs``) to reuse prepared data.
    """
    policy_path = Path(policy_path)
    meta_path = Path(str(policy_path) + ".meta.json")
    meta: dict[str, Any] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    ticker = str(_first_set(ticker, meta.get("ticker"), default="SBER")).upper()
    leverage = float(_first_set(leverage, meta.get("leverage"), default=1.0))
    cost_penalty = float(_first_set(cost_penalty, meta.get("cost_penalty"), default=0.0))
    algo = str(meta.get("algo") or "dqn")

    if packs is None:
        packs = prepare_rl_packs(
            ticker,
            data_dir,
            lookback_days=int(_first_set(lookback_days, meta.get("lookback_days"), default=900)),
            interval_minutes=int(
                _first_set(interval_minutes, meta.get("interval_minutes"), default=60)
            ),
            holdout_months=int(_first_set(holdout_months, meta.get("holdout_months"), default=6)),
            val_months=int(_first_set(val_months, meta.get("val_months"), default=3)),
            use_alpha=bool(_first_set(use_alpha, meta.get("use_alpha"), default=True)),
        )
    key = _SPLIT_KEYS.get(split.lower())
    if key is None:
        raise ValueError(f"unknown split {split!r} (use 'val' or 'test')")
    packed = packs.get(key)
    if packed is None:
        raise RuntimeError(f"empty/short {key} window")

    vec_path = Path(
        meta.get("vecnormalize_path")
        or str(policy_path.with_suffix("")) + ".vecnormalize.pkl"
    )
    venv = _eval_venv(
        packed,
        leverage=leverage,
        cost_penalty=cost_penalty,
        initial_cash=initial_cash,
        vec_path=vec_path,
    )
    model = algo_class(algo).load(str(policy_path), env=venv)

    ev = evaluate_pack(
        model=model,
        algo=algo,
        venv=venv,
        packed=packed,
        initial_cash=initial_cash,
        split_name=key,
    )

    run_id = meta.get("run_id") or policy_path.stem
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = (
        Path(out_dir)
        if out_dir
        else Path("logs/simulations") / f"sim_rl_{run_id}_{stamp}"
    )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"time": ev["times"], "equity": ev["equity"]}).to_parquet(
        out / "equity.parquet"
    )

    summary = {
        "ok": True,
        "kind": "rl_backtest",
        "run_id": run_id,
        "ticker": ticker,
        "algo": algo,
        "agent": meta.get("agent"),
        "policy": str(policy_path),
        "out_dir": str(out),
        "evaluated_at": _utc(),
        **{k: v for k, v in ev.items() if k not in {"equity", "times"}},
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if meta_path.exists():
        meta[key] = {
            "ret": summary.get("ret"),
            "ann_ret": summary.get("ann_ret"),
            "max_dd": summary.get("max_dd"),
            "sharpe": summary.get("sharpe"),
            "n_trades": summary.get("n_trades"),
            "n_orders": summary.get("n_orders"),
            "buy_hold_ret": summary.get("buy_hold_ret"),
            "sim_dir": str(out),
        }
        if key == "test":
            meta["holdout"] = meta[key]  # key read by the web UI
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    logger.info(
        "backtest run_id=%s split=%s ret=%s bh=%s",
        run_id,
        key,
        summary.get("ret"),
        summary.get("buy_hold_ret"),
    )
    return summary
