"""Train one SB3/sb3-contrib agent on a single ticker."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from traider.rl.algorithms import AgentSpec, build_model
from traider.rl.checkpoint_selection import ValidationCheckpoint
from traider.rl.env import SingleStockTradingEnv
from traider.rl.execution import bar_clock, execution_options
from traider.rl.features import prepare_rl_packs

logger = logging.getLogger(__name__)


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_env_fns(
    packed: dict[str, Any],
    *,
    leverage: float,
    cost_penalty: float,
    episode_length: int,
    seed: int,
    n_envs: int = 1,
    execution: dict[str, float],
):
    _, days = bar_clock(packed["index"])

    def _factory(i: int):
        def _make():
            env = SingleStockTradingEnv(
                packed["features"],
                packed["open"],
                packed["close"],
                packed["volume"],
                leverage=leverage,
                cost_penalty=cost_penalty,
                episode_length=episode_length,
                randomize_start=True,
                seed=seed + i,
                day_ids=days,
                **execution,
            )
            return Monitor(env)

        return _make

    return [_factory(i) for i in range(max(1, n_envs))]


def train_agent(
    spec: AgentSpec,
    *,
    ticker: str,
    data_dir: str | Path,
    out_dir: str | Path,
    lookback_days: int = 900,
    interval_minutes: int = 60,
    holdout_months: int = 6,
    val_months: int = 3,
    run_id: str | None = None,
    n_envs: int = 2,
    use_alpha: bool = True,
    packs: dict[str, Any] | None = None,
    execution: dict[str, float] | None = None,
    select_checkpoint: bool = True,
) -> dict[str, Any]:
    """Train ``spec`` on the train split and save policy + VecNormalize + meta.

    Pass ``packs`` (from ``prepare_rl_packs``) to reuse prepared data across agents.
    Checkpoint comparison observes only the validation pack.
    """
    costs = execution_options(execution, training=True)
    ticker = ticker.upper()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_id or f"{ticker.lower()}_{spec.name}"

    if packs is None:
        packs = prepare_rl_packs(
            ticker,
            data_dir,
            lookback_days=lookback_days,
            interval_minutes=interval_minutes,
            holdout_months=holdout_months,
            val_months=val_months,
            use_alpha=use_alpha,
        )
    train_pack = packs["train"]
    train_df = packs["train_df"]
    val_df = packs["val_df"]
    test_df = packs["test_df"]
    val_pack = packs.get("val")
    policy_path = out_dir / f"{run_id}.zip"
    vec_path = out_dir / f"{run_id}.vecnormalize.pkl"
    checkpoint = None

    # Off-policy agents (DQN/QR-DQN) learn from a replay buffer: one env is enough.
    env_n = 1 if spec.algo.lower() in {"dqn", "qrdqn"} else max(1, int(n_envs))
    venv = DummyVecEnv(
        _make_env_fns(
            train_pack,
            leverage=spec.leverage,
            cost_penalty=spec.cost_penalty,
            episode_length=spec.episode_length,
            seed=spec.seed,
            n_envs=env_n,
            execution=costs,
        )
    )
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True)

    try:
        model = build_model(
            spec.algo,
            venv,
            policy=spec.policy,
            learning_rate=spec.learning_rate,
            net_arch=spec.net_arch,
            seed=spec.seed,
            extras=spec.extras,
        )
        with TemporaryDirectory(prefix="training-", dir=out_dir) as staging:
            staged_policy = Path(staging) / policy_path.name
            staged_vec = Path(staging) / vec_path.name
            if select_checkpoint and val_pack is not None:
                checkpoint = ValidationCheckpoint(
                    val_pack,
                    algo=spec.algo,
                    leverage=spec.leverage,
                    cost_penalty=spec.cost_penalty,
                    execution=costs,
                    total_timesteps=int(spec.total_timesteps),
                    policy_path=staged_policy,
                    vec_path=staged_vec,
                )
            model.learn(total_timesteps=int(spec.total_timesteps), callback=checkpoint, progress_bar=False)
            if checkpoint is None:
                model.save(str(staged_policy))
                venv.save(str(staged_vec))
            staged_vec.replace(vec_path)
            staged_policy.replace(policy_path)
    finally:
        venv.close()
        if checkpoint is not None:
            checkpoint.env.close()

    meta = {
        "run_id": run_id,
        "kind": "rl_sb3",
        "ticker": ticker,
        "agent": spec.name,
        "algo": spec.algo,
        "policy": spec.policy,
        "seed": spec.seed,
        "leverage": spec.leverage,
        "cost_penalty": spec.cost_penalty,
        "execution": costs,
        "learning_rate": spec.learning_rate,
        "net_arch": list(spec.net_arch),
        "total_timesteps": spec.total_timesteps,
        "selected_timesteps": checkpoint.best_step if checkpoint is not None else model.num_timesteps,
        "checkpoint_validation": checkpoint.comparisons if checkpoint is not None else [],
        "episode_length": spec.episode_length,
        "lookback_days": lookback_days,
        "interval_minutes": interval_minutes,
        "holdout_months": holdout_months,
        "val_months": val_months,
        "use_alpha": bool(packs.get("alpha")),
        "train_bars": int(len(train_df)),
        "val_bars": int(len(val_df)) if val_df is not None else 0,
        "holdout_bars": int(len(test_df)) if test_df is not None else 0,
        "data_as_of": packs.get("data_as_of"),
        "n_envs": int(env_n),
        "feat_dim": int(train_pack["features"].shape[1]),
        "policy_path": str(policy_path),
        "vecnormalize_path": str(vec_path),
        "trained_at": _utc(),
    }
    meta_path = Path(str(policy_path) + ".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    logger.info("trained run_id=%s algo=%s steps=%d", run_id, spec.algo, spec.total_timesteps)
    return meta
