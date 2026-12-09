"""Registry used by the Traider CLI and server."""
from __future__ import annotations

import os
from importlib.metadata import entry_points

from traider.sdk import TrainingPipeline
from traider.sdk.builtins import CROSS_SECTIONAL_ID, NOTE_TORCH_ID, PORTFOLIO_RL_ID, builtin_algorithms

ENTRY_POINT_GROUP = "traider.training"
LEGACY_JOB_IDS = frozenset({
    "train_alpha_rank", "nested_wf_rank", "train_rl_sweep", "train_note_torch",
})
ARCHIVED_ALGORITHM_IDS = (LEGACY_JOB_IDS - {NOTE_TORCH_ID}) | {CROSS_SECTIONAL_ID}
ACTIVE_JOB_IDS = frozenset({PORTFOLIO_RL_ID, NOTE_TORCH_ID})
BUILTIN_IDS = ARCHIVED_ALGORITHM_IDS | ACTIVE_JOB_IDS


def enabled_plugins() -> frozenset[str]:
    return frozenset(
        name.strip() for name in os.environ.get("TRAIDER_TRAINING_PLUGINS", "").split(",") if name.strip()
    )


def sdk_job_allowed(algorithm_id: str) -> bool:
    return algorithm_id in ACTIVE_JOB_IDS or algorithm_id in enabled_plugins()


def application_pipeline(*, plugins: bool = True) -> TrainingPipeline:
    """Load built-ins plus entry points explicitly enabled by the operator.

    Each entry point resolves to a no-argument factory for a TrainingAlgorithm.
    API requests select registered IDs; they never supply modules or script paths.
    """
    algorithms = list(builtin_algorithms())
    if not plugins:
        return TrainingPipeline(algorithms)
    enabled = enabled_plugins()
    if not enabled:
        return TrainingPipeline(algorithms)
    found: dict[str, list] = {}
    for entry in entry_points(group=ENTRY_POINT_GROUP):
        if entry.name in enabled:
            found.setdefault(entry.name, []).append(entry)
    for name in sorted(enabled):
        matches = found.get(name, [])
        if len(matches) != 1:
            raise ValueError(f"Training plugin {name!r} must have exactly one installed {ENTRY_POINT_GROUP} entry point")
        algorithm = matches[0].load()()
        if algorithm.id != name:
            raise ValueError(f"Training plugin ID {algorithm.id!r} must match entry point {name!r}")
        algorithms.append(algorithm)
    return TrainingPipeline(algorithms)
