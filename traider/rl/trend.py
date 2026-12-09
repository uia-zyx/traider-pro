"""Causal rule-based trend sleeves evaluated on the same sim as RL policies.

These are not trained; they provide honest alternatives that often beat
stuck one-trade RL agents and can enter the portfolio via the same
validation filter.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.logutil import rl_simulations_dir
from traider.rl.env import ACTION_TO_EXPOSURE, FLAT_ACTION
from traider.rl.evaluation import (
    evaluate_path,
    holdout_fields,
    leaderboard_row,
    make_eval_env,
    validation_fields,
    with_baselines,
)
from traider.rl.execution import execution_options

# Exposure indices: (-1, -0.5, 0, 0.5, 1)
_LONG = ACTION_TO_EXPOSURE.index(1.0)
_SHORT = ACTION_TO_EXPOSURE.index(-1.0)
_FLAT = FLAT_ACTION


def donchian_actions(close: np.ndarray, *, lookback: int = 48) -> np.ndarray:
    """Breakout: long above lookback high, short below lookback low, else flat."""
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    actions = np.full(n, _FLAT, dtype=np.int64)
    if n <= lookback + 2:
        return actions
    for t in range(lookback, n):
        window = c[t - lookback : t]
        hi = float(window.max())
        lo = float(window.min())
        px = float(c[t])
        if px >= hi:
            actions[t] = _LONG
        elif px <= lo:
            actions[t] = _SHORT
        else:
            actions[t] = _FLAT
    return actions


def momentum_actions(close: np.ndarray, *, lookback: int = 96) -> np.ndarray:
    """Sign of lookback return → full long/short; near-zero → flat."""
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    actions = np.full(n, _FLAT, dtype=np.int64)
    if n <= lookback + 2:
        return actions
    for t in range(lookback, n):
        r = c[t] / max(c[t - lookback], 1e-12) - 1.0
        if r > 0.01:
            actions[t] = _LONG
        elif r < -0.01:
            actions[t] = _SHORT
        else:
            actions[t] = _FLAT
    return actions


def ema_cross_actions(close: np.ndarray, *, fast: int = 24, slow: int = 96) -> np.ndarray:
    """EMA fast/slow cross with hysteresis."""
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    actions = np.full(n, _FLAT, dtype=np.int64)
    if n < slow + 2:
        return actions
    s = pd.Series(c)
    ema_f = s.ewm(span=fast, adjust=False).mean().to_numpy()
    ema_s = s.ewm(span=slow, adjust=False).mean().to_numpy()
    for t in range(slow, n):
        if ema_f[t] > ema_s[t] * 1.001:
            actions[t] = _LONG
        elif ema_f[t] < ema_s[t] * 0.999:
            actions[t] = _SHORT
        else:
            actions[t] = _FLAT
    return actions


TREND_SPECS: list[tuple[str, float, Any]] = [
    ("donch_48", 2.0, lambda c: donchian_actions(c, lookback=48)),
    ("donch_96", 2.5, lambda c: donchian_actions(c, lookback=96)),
    ("mom_96", 2.0, lambda c: momentum_actions(c, lookback=96)),
    ("mom_192", 2.5, lambda c: momentum_actions(c, lookback=192)),
    ("ema_24_96", 2.0, lambda c: ema_cross_actions(c, fast=24, slow=96)),
]


def evaluate_action_path(
    packed: dict[str, Any],
    actions: np.ndarray,
    *,
    leverage: float,
    out_dir: Path | None = None,
    split_name: str = "test",
    initial_cash: float = 1_000_000.0,
    overnight_borrow_rate: float = 0.0,
    overnight_short_rate: float = 0.0,
    fee_rate: float = 0.0003,
    slippage: float = 0.0001,
) -> dict[str, Any]:
    """Walk ``SingleStockTradingEnv`` with a fixed action sequence."""
    costs = execution_options({
        "fee_rate": fee_rate,
        "slippage": slippage,
        "overnight_borrow_rate": overnight_borrow_rate,
        "overnight_short_rate": overnight_short_rate,
    })
    env = make_eval_env(packed, leverage=leverage, initial_cash=initial_cash, execution=costs)
    try:
        ev = evaluate_path(env, packed, lambda _obs, t: int(actions[min(t, len(actions) - 1)]))
    finally:
        env.close()
    result = with_baselines(ev, packed, initial_cash, split_name, costs)
    equity = result.pop("equity")
    times = result.pop("times")
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"time": times, "equity": equity}).to_parquet(out_dir / "equity.parquet")
        (out_dir / "summary.json").write_text(
            json.dumps({**result, "out_dir": str(out_dir)}, ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        result["out_dir"] = str(out_dir)
    return result


def evaluate_trend_sleeves(
    packs: dict[str, Any],
    *,
    ticker: str,
    stamp: str,
    execution: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Score all trend specs on val (admission) and test (report)."""
    rows: list[dict[str, Any]] = []
    for name, lev, maker in TREND_SPECS:
        run_id = f"{ticker.lower()}_{name}_{stamp}"
        row = leaderboard_row(ticker, run_id, agent=name, algo="trend", seed=0, leverage=lev)
        try:
            val_pack = packs.get("val")
            test_pack = packs.get("test")
            if val_pack is None:
                row["error"] = "missing validation pack"
                rows.append(row)
                continue
            # Actions computed on full close then sliced — causal lookbacks only use past.
            full_close = packs["frame"]["close"].to_numpy(dtype=np.float64)
            full_actions = maker(full_close)
            frame_index = packs["frame"].index
            val_idx = frame_index.get_indexer(packs["val_df"].index)
            val_actions = full_actions[val_idx]

            costs = execution_options(execution)
            val_bt = evaluate_action_path(
                val_pack,
                val_actions,
                leverage=lev,
                out_dir=rl_simulations_dir() / f"sim_val_{run_id}",
                split_name="val",
                **costs,
            )
            row.update(validation_fields(val_bt))
            if test_pack is None:
                row["error"] = "missing test pack"
                rows.append(row)
                continue
            test_idx = frame_index.get_indexer(packs["test_df"].index)
            test_bt = evaluate_action_path(
                test_pack,
                full_actions[test_idx],
                leverage=lev,
                out_dir=rl_simulations_dir() / f"sim_{run_id}",
                split_name="test",
                **costs,
            )
            row.update(holdout_fields(test_bt))
        except Exception as exc:  # noqa: BLE001 — surface in leaderboard
            row["error"] = f"trend: {exc}"
        rows.append(row)
    return rows
