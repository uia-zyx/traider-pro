"""Training contracts and explicit algorithm dispatch."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from enum import Enum
from numbers import Integral, Real
from os import PathLike
from pathlib import Path, PurePath
from types import MappingProxyType
from typing import Any, Protocol, TypeAlias, overload

JSONValue: TypeAlias = str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]


@dataclass(frozen=True, init=False)
class TrainingContext:
    """Run configuration, input location, and independent destinations for outputs."""

    config: Mapping[str, Any]
    data_dir: Path
    checkpoint_dir: Path
    artifact_dir: Path

    def __init__(
        self,
        config: Mapping[str, Any],
        data_dir: str | PathLike[str],
        checkpoint_dir: str | PathLike[str],
        artifact_dir: str | PathLike[str],
    ) -> None:
        object.__setattr__(self, "config", MappingProxyType(dict(config)))
        object.__setattr__(self, "data_dir", Path(data_dir).expanduser().resolve())
        object.__setattr__(self, "checkpoint_dir", Path(checkpoint_dir).expanduser().resolve())
        object.__setattr__(self, "artifact_dir", Path(artifact_dir).expanduser().resolve())


class TrainingAlgorithm(Protocol):
    """Implement the training step and return its report."""

    @property
    def id(self) -> str: ...

    @property
    def title(self) -> str: ...

    def run(self, context: TrainingContext) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class TrainingRequest:
    """Select an algorithm and specify the context of a run."""

    algorithm_id: str
    context: TrainingContext


@overload
def _json_value(value: Mapping[str, Any]) -> dict[str, JSONValue]: ...


@overload
def _json_value(value: Any) -> JSONValue: ...


def _json_value(value: Any) -> JSONValue:
    if isinstance(value, Enum):
        return _json_value(value.value)
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("training result mappings require string keys")
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    # NumPy arrays and scalar booleans are common in model reports. Avoid
    # importing any ML dependency while loading the SDK or building a catalog.
    if type(value).__module__.split(".")[0] == "numpy" and hasattr(value, "tolist"):
        return _json_value(value.tolist())
    raise TypeError(f"unsupported training result value: {type(value).__name__}")


@dataclass(frozen=True)
class TrainingResult:
    """The result envelope and JSON-safe report returned by the algorithm."""

    algorithm_id: str
    payload: Mapping[str, JSONValue]

    def __post_init__(self) -> None:
        if not isinstance(self.payload, Mapping):
            raise TypeError("training algorithm must return a mapping")
        payload = _json_value(self.payload)
        if not isinstance(payload.get("ok", True), bool):
            raise TypeError("training result 'ok' must be a boolean")
        object.__setattr__(self, "payload", MappingProxyType(payload))

    @property
    def ok(self) -> bool:
        return self.payload.get("ok", True) is True

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a JSON object with the algorithm ID, status and report."""
        return {
            "algorithm_id": self.algorithm_id,
            "ok": self.ok,
            "payload": _json_value(self.payload),
        }


class TrainingRegistry:
    """Register concrete algorithms without import strings or global state."""

    def __init__(self, algorithms: Iterable[TrainingAlgorithm] = ()) -> None:
        self._algorithms: dict[str, TrainingAlgorithm] = {}
        for algorithm in algorithms:
            self.register(algorithm)

    def register(self, algorithm: TrainingAlgorithm) -> None:
        if (
            not isinstance(algorithm.id, str)
            or not algorithm.id
            or any(ch.isspace() for ch in algorithm.id)
        ):
            raise ValueError("training algorithm ID must be a non-empty string without whitespace")
        if not isinstance(algorithm.title, str) or not algorithm.title.strip():
            raise ValueError("training algorithm title must be a non-empty string")
        if algorithm.id in self._algorithms:
            raise ValueError(f"duplicate training algorithm ID: {algorithm.id}")
        if not callable(algorithm.run):
            raise TypeError("training algorithm must provide a run method")
        self._algorithms[algorithm.id] = algorithm

    def get(self, algorithm_id: str) -> TrainingAlgorithm:
        try:
            return self._algorithms[algorithm_id]
        except KeyError:
            raise ValueError(f"unknown training algorithm: {algorithm_id}") from None

    def catalog(self) -> list[dict[str, str]]:
        return [{"id": name, "title": item.title} for name, item in self._algorithms.items()]


class TrainingPipeline:
    """Run registered trainers using a shared workspace and result contract."""

    def __init__(self, algorithms: Iterable[TrainingAlgorithm] | TrainingRegistry = ()) -> None:
        self.registry = (
            algorithms if isinstance(algorithms, TrainingRegistry) else TrainingRegistry(algorithms)
        )

    def catalog(self) -> list[dict[str, str]]:
        return self.registry.catalog()

    @overload
    def run(self, algorithm_id: str, context: TrainingContext) -> TrainingResult: ...

    @overload
    def run(self, algorithm_id: TrainingRequest) -> TrainingResult: ...

    def run(
        self, algorithm_id: str | TrainingRequest, context: TrainingContext | None = None
    ) -> TrainingResult:
        if isinstance(algorithm_id, TrainingRequest):
            if context is not None:
                raise TypeError("context is already provided by the training request")
            context = algorithm_id.context
            algorithm_id = algorithm_id.algorithm_id
        if not isinstance(context, TrainingContext):
            raise TypeError("run requires a TrainingContext")
        algorithm = self.registry.get(algorithm_id)
        context.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        context.artifact_dir.mkdir(parents=True, exist_ok=True)
        return TrainingResult(algorithm_id, algorithm.run(context))
