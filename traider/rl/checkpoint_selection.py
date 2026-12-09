"""Choose a training checkpoint using only the chronological validation pack."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from stable_baselines3.common.callbacks import BaseCallback

from traider.rl.evaluation import evaluate_pack, make_eval_venv, validation_fields
from traider.rl.selection import passes_val_filter, val_rank_key


class ValidationCheckpoint(BaseCallback):
    """Evaluate after one-third, two-thirds, and the final optimizer update."""

    def __init__(
        self,
        packed: dict[str, Any],
        *,
        algo: str,
        leverage: float,
        cost_penalty: float,
        execution: dict[str, float],
        total_timesteps: int,
        policy_path: Path,
        vec_path: Path,
    ) -> None:
        super().__init__()
        self.packed = packed
        self.algo = algo
        self.execution = execution
        self.policy_path = policy_path
        self.vec_path = vec_path
        self.env = make_eval_venv(
            packed,
            leverage=leverage,
            cost_penalty=cost_penalty,
            initial_cash=1_000_000.0,
            vec_path=None,
            execution=execution,
        )
        self.pending = [max(1, total_timesteps // 3), max(1, 2 * total_timesteps // 3)]
        self.comparisons: list[dict[str, Any]] = []
        self.best_rank: tuple[bool, float, float, float] | None = None
        self.best_step: int | None = None

    def _on_rollout_start(self) -> None:
        if self.pending and self.num_timesteps >= self.pending[0]:
            self.pending = [step for step in self.pending if self.num_timesteps < step]
            self._compare()

    def _on_step(self) -> bool:
        return True

    def _on_training_end(self) -> None:
        self._compare()

    def _compare(self) -> None:
        result = evaluate_pack(
            model=self.model,
            algo=self.algo,
            venv=self.env,
            packed=self.packed,
            split_name="val",
            execution=self.execution,
        )
        fields = validation_fields(result)
        admitted = passes_val_filter(fields)
        ranking = (admitted, *val_rank_key(fields))
        self.comparisons.append({
            "timesteps": self.num_timesteps,
            "sharpe": fields["val_sharpe"],
            "stability_sharpe": fields["val_stability_sharpe"],
            "passes_validation": admitted,
        })
        if self.best_rank is None or ranking >= self.best_rank:
            self.model.save(str(self.policy_path))
            self.model.get_vec_normalize_env().save(str(self.vec_path))
            self.best_rank = ranking
            self.best_step = self.num_timesteps
