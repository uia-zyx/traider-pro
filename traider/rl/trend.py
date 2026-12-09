"""Causal rule-based trend sleeves evaluated on the same sim as RL policies.

These are not trained; they provide honest alternatives that often beat
stuck one-trade RL agents and can enter the portfolio via the same
validation filter.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.eval.metrics import summarize_equity_path
from traider.rl.backtest import buy_and_hold_metrics
from traider.rl.env import ACTION_TO_EXPOSURE, FLAT_ACTION, SingleStockTradingEnv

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
    idx = packed["index"]
    bar_times = np.asarray(
        [int(pd.Timestamp(t).timestamp()) for t in idx], dtype=np.int64
    )
    env = SingleStockTradingEnv(
        packed["features"],
        packed["open"],
        packed["close"],
        packed["volume"],
        leverage=leverage,
        fee_rate=fee_rate,
        slippage=slippage,
        cost_penalty=0.0,
        initial_cash=initial_cash,
        episode_length=None,
        randomize_start=False,
        overnight_borrow_rate=overnight_borrow_rate,
        overnight_short_rate=overnight_short_rate,
        bar_times=bar_times,
        seed=0,
    )
    raw_obs, _ = env.reset(options={"start": 0})
    del raw_obs
    equity = [initial_cash]
    times = [int(bar_times[0])]
    action_changes = 0
    n_orders = 0
    overnight_total = 0.0
    prev = _FLAT
    weights: list[float] = []
    done = False
    t = 0
    while not done:
        act = int(actions[min(t, len(actions) - 1)])
        if act != prev:
            action_changes += 1
        prev = act
        _obs, _rew, terminated, truncated, info = env.step(act)
        done = bool(terminated or truncated)
        equity.append(float(info["equity"]))
        n_orders += int(info.get("n_orders") or 0)
        overnight_total += float(info.get("overnight_paid") or 0.0)
        weights.append(float(info.get("weight") or 0.0))
        t_i = min(int(info["t"]), len(idx) - 1)
        times.append(int(bar_times[t_i]))
        t += 1

    metrics = summarize_equity_path(equity, times=times, initial_capital=initial_cash)
    bh = buy_and_hold_metrics(
        packed["close"][: len(equity)], times, leverage=1.0, initial_cash=initial_cash
    )
    w = np.asarray(weights, dtype=np.float64)
    result = {
        "ok": True,
        "split": split_name,
        "n_trades": action_changes,
        "n_orders": n_orders,
        "overnight_paid": overnight_total,
        "mean_weight": float(w.mean()) if w.size else 0.0,
        "mean_abs_weight": float(np.abs(w).mean()) if w.size else 0.0,
        "bars": len(equity) - 1,
        "buy_hold_ret": bh.get("ret"),
        "buy_hold_ann_ret": bh.get("ann_ret"),
        **metrics,
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"time": times, "equity": equity}).to_parquet(out_dir / "equity.parquet")
        (out_dir / "summary.json").write_text(
            __import__("json").dumps({**result, "out_dir": str(out_dir)}, ensure_ascii=False, indent=2)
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
    out_root: Path,
) -> list[dict[str, Any]]:
    """Score all trend specs on val (admission) and test (report)."""
    rows: list[dict[str, Any]] = []
    for name, lev, maker in TREND_SPECS:
        run_id = f"{ticker.lower()}_{name}_{stamp}"
        row: dict[str, Any] = {
            "run_id": run_id,
            "ticker": ticker,
            "agent": name,
            "algo": "trend",
            "seed": 0,
            "leverage": lev,
            "ok": False,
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
        try:
            val_pack = packs.get("val")
            test_pack = packs.get("test")
            if val_pack is None or test_pack is None:
                row["error"] = "missing val/test pack"
                rows.append(row)
                continue
            # Actions computed on full close then sliced — causal lookbacks only use past.
            full_close = packs["frame"]["close"].to_numpy(dtype=np.float64)
            full_actions = maker(full_close)
            frame_index = packs["frame"].index
            val_idx = frame_index.get_indexer(packs["val_df"].index)
            test_idx = frame_index.get_indexer(packs["test_df"].index)
            val_actions = full_actions[val_idx]
            test_actions = full_actions[test_idx]

            val_bt = evaluate_action_path(
                val_pack,
                val_actions,
                leverage=lev,
                out_dir=Path("logs/simulations") / f"sim_val_{run_id}",
                split_name="val",
            )
            test_bt = evaluate_action_path(
                test_pack,
                test_actions,
                leverage=lev,
                out_dir=Path("logs/simulations") / f"sim_{run_id}",
                split_name="test",
            )
            row.update(
                {
                    "ok": bool(test_bt.get("ok")),
                    "val_ret": val_bt.get("ret"),
                    "val_sharpe": val_bt.get("sharpe"),
                    "val_buy_hold_ret": val_bt.get("buy_hold_ret"),
                    "val_n_trades": val_bt.get("n_trades"),
                    "val_max_dd": val_bt.get("max_dd"),
                    "ret": test_bt.get("ret"),
                    "ann_ret": test_bt.get("ann_ret"),
                    "max_dd": test_bt.get("max_dd"),
                    "sharpe": test_bt.get("sharpe"),
                    "n_trades": test_bt.get("n_trades"),
                    "n_orders": test_bt.get("n_orders"),
                    "buy_hold_ret": test_bt.get("buy_hold_ret"),
                    "sim_dir": test_bt.get("out_dir"),
                    "error": test_bt.get("error"),
                }
            )
        except Exception as exc:  # noqa: BLE001 — surface in leaderboard
            row["error"] = f"trend: {exc}"
        rows.append(row)
        _ = out_root  # reserved for future policy dumps
    return rows
