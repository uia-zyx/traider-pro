"""Algorithm registry: Stable-Baselines3 + sb3-contrib policies."""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from stable_baselines3.common.base_class import BaseAlgorithm
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

logger = logging.getLogger(__name__)

SUPPORTED_ALGOS = ("dqn", "qrdqn", "ppo", "rppo")


@dataclass(frozen=True)
class AgentSpec:
    """One named training agent in the sweep loop."""

    name: str
    algo: str
    policy: str
    leverage: float = 1.0
    # Extra turnover drag on top of broker fees. Keep near 0 — large values
    # taught policies to open once and never trade (see sim failure diag).
    cost_penalty: float = 0.0
    learning_rate: float = 3e-4
    net_arch: tuple[int, ...] = (64, 64)
    seed: int = 0
    total_timesteps: int = 160_000
    episode_length: int = 768
    extras: dict[str, Any] | None = None


def resolve_device(requested: str | None = None) -> str:
    """Return ``requested`` if given, else ``cuda`` when available, else ``cpu``."""
    if requested:
        return str(requested)
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def algo_class(algo: str):
    """Resolve an algorithm key to its SB3 / sb3-contrib class (lazy import)."""
    key = (algo or "").lower()
    if key not in SUPPORTED_ALGOS:
        raise ValueError(f"unsupported algo: {algo!r} (supported: {SUPPORTED_ALGOS})")
    if key in {"dqn", "ppo"}:
        from stable_baselines3 import DQN, PPO

        return DQN if key == "dqn" else PPO
    try:
        from sb3_contrib import QRDQN, RecurrentPPO
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "sb3-contrib is required for QRDQN/RecurrentPPO. Install traider[rl]."
        ) from exc
    return QRDQN if key == "qrdqn" else RecurrentPPO


def _policy_kwargs(net_arch: tuple[int, ...], algo: str, device: str) -> dict[str, Any]:
    if algo in {"ppo", "rppo"}:
        return {"net_arch": dict(pi=list(net_arch), vf=list(net_arch))}
    kwargs: dict[str, Any] = {"net_arch": list(net_arch)}
    if algo == "qrdqn" and device == "cpu":
        # Quantile loss compares all pairs, so CPU cost grows quadratically.
        kwargs["n_quantiles"] = 51
    return kwargs


def _value_defaults(algo: str, *, device: str) -> dict[str, Any]:
    """SB3 defaults tuned for short financial episodes; larger batches on CUDA."""
    on_gpu = str(device).startswith("cuda")
    if algo in {"dqn", "qrdqn"}:
        return {
            "buffer_size": 200_000,
            "learning_starts": 2_000,
            "batch_size": 256 if on_gpu else 128,
            "tau": 1.0,
            "gamma": 0.99,
            "train_freq": 4,
            "gradient_steps": 4 if on_gpu else 1,
            "target_update_interval": 400,
            "exploration_fraction": 0.35,
            "exploration_final_eps": 0.05,
        }
    if algo == "ppo":
        return {
            "n_steps": 768 if on_gpu else 256,
            "batch_size": 1536 if on_gpu else 128,
            "n_epochs": 10,
            "gamma": 0.99,
            "ent_coef": 0.02,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
        }
    if algo == "rppo":
        return {
            "n_steps": 256 if on_gpu else 128,
            "batch_size": 512 if on_gpu else 64,
            "n_epochs": 10,
            "gamma": 0.99,
            "ent_coef": 0.015,
            "gae_lambda": 0.95,
        }
    raise ValueError(f"unsupported algo: {algo!r}")


def build_model(
    algo: str,
    env: "VecNormalize | DummyVecEnv",
    *,
    policy: str,
    learning_rate: float,
    net_arch: tuple[int, ...],
    seed: int,
    extras: dict[str, Any] | None = None,
) -> "BaseAlgorithm":
    """Instantiate an SB3 model; device is auto-detected unless ``extras['device']``."""
    cls = algo_class(algo)
    key = algo.lower()
    user = dict(extras or {})
    device = resolve_device(user.pop("device", None))

    kwargs: dict[str, Any] = {
        "learning_rate": learning_rate,
        "policy_kwargs": _policy_kwargs(net_arch, key, device),
        "seed": seed,
        "verbose": 0,
        "device": device,
    }
    kwargs.update(_value_defaults(key, device=device))
    kwargs.update(user)
    logger.info("build_model algo=%s device=%s", key, device)
    return cls(policy, env, **kwargs)


def default_agent_roster(n_models: int = 10) -> list[AgentSpec]:
    """Elite-first roster: trade-friendly costs, mixed leverage, PPO/QRDQN/RPPO."""
    roster = [
        # Zero extra cost — rely on broker fees so agents keep trading.
        AgentSpec("ppo_bal", "ppo", "MlpPolicy", 2.0, 0.0, 3e-4, (128, 128), 5, 320_000),
        AgentSpec("qrdqn_bal", "qrdqn", "MlpPolicy", 2.0, 0.0, 3e-4, (128, 64), 0, 280_000),
        AgentSpec("rppo_mem", "rppo", "MlpLstmPolicy", 2.0, 0.0, 3e-4, (64, 64), 7, 260_000),
        AgentSpec("ppo_flat", "ppo", "MlpPolicy", 1.5, 0.0, 3e-4, (64, 64), 11, 240_000),
        AgentSpec("ppo_seed2", "ppo", "MlpPolicy", 2.0, 0.0, 3e-4, (128, 128), 15, 320_000),
        AgentSpec("ppo_lev25", "ppo", "MlpPolicy", 2.5, 0.001, 3e-4, (128, 128), 6, 340_000),
        AgentSpec("qrdqn_fast", "qrdqn", "MlpPolicy", 2.0, 0.0, 8e-4, (128, 64), 1, 280_000),
        AgentSpec("ppo_wide", "ppo", "MlpPolicy", 2.0, 0.001, 3e-4, (256, 128), 21, 340_000),
        AgentSpec("ppo_aggr", "ppo", "MlpPolicy", 3.0, 0.002, 5e-4, (128, 128), 9, 360_000),
        AgentSpec("qrdqn_wide", "qrdqn", "MlpPolicy", 2.5, 0.001, 3e-4, (256, 128), 2, 280_000),
        AgentSpec("dqn_bal", "dqn", "MlpPolicy", 2.0, 0.0, 3e-4, (128, 64), 3, 240_000),
        AgentSpec("qrdqn_lev3", "qrdqn", "MlpPolicy", 3.0, 0.002, 3e-4, (128, 64), 8, 280_000),
    ]
    if n_models <= len(roster):
        return roster[:n_models]
    extra: list[AgentSpec] = []
    i = 0
    while len(roster) + len(extra) < n_models:
        b = roster[i % len(roster)]
        extra.append(replace(b, name=f"{b.name}_s{30 + i}", seed=30 + i))
        i += 1
    return roster + extra
