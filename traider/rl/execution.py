"""Execution assumptions shared by RL training and evaluation."""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd


DEFAULT_EXECUTION = {
    "fee_rate": 0.0003,
    "slippage": 0.0001,
    "overnight_borrow_rate": 0.0,
    "overnight_short_rate": 0.0,
}

DEFAULT_TRAINING_EXECUTION = {
    **DEFAULT_EXECUTION,
    "overnight_borrow_rate": 0.2,
    "overnight_short_rate": 0.1,
}


def execution_options(
    config: Mapping[str, float] | None = None, *, training: bool = False,
) -> dict[str, float]:
    if config is not None and not isinstance(config, Mapping):
        raise ValueError("RL execution must be an object")
    options = dict(DEFAULT_TRAINING_EXECUTION if training else DEFAULT_EXECUTION)
    for key, raw in (config or {}).items():
        if key not in options:
            raise ValueError(f"unknown RL execution option: {key}")
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"execution.{key} must be a rate in [0, 1]") from exc
        if isinstance(raw, bool) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"execution.{key} must be a rate in [0, 1]")
        if key == "slippage" and value >= 2.0 / 3.0:
            raise ValueError("execution.slippage must keep the simulated sell price positive")
        options[key] = value
    return options


def bar_clock(index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Return Unix seconds and matching Moscow calendar day IDs for MOEX bars."""
    idx = pd.DatetimeIndex(index)
    local = idx.tz_localize("Europe/Moscow") if idx.tz is None else idx.tz_convert("Europe/Moscow")
    times = local.as_unit("s").asi8
    days = local.tz_localize(None).to_numpy(dtype="datetime64[D]").astype(np.int64)
    return times, days
