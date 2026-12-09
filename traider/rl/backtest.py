"""Validation / holdout evaluation for SB3 single-ticker policies."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from traider.logutil import rl_simulations_dir
from traider.rl.algorithms import algo_class
from traider.rl.evaluation import buy_and_hold_metrics, evaluate_pack, make_eval_venv
from traider.rl.execution import execution_options
from traider.rl.features import prepare_rl_packs

logger = logging.getLogger(__name__)

_SPLIT_KEYS = {"val": "val", "validation": "val", "test": "test", "holdout": "test"}


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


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
    execution: dict[str, float] | None = None,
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
    costs = execution_options(execution if execution is not None else meta.get("execution"))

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
            data_as_of=(
                meta.get("data_as_of")
                if interval_minutes in (None, meta.get("interval_minutes"))
                else None
            ),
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
    venv = make_eval_venv(
        packed,
        leverage=leverage,
        cost_penalty=cost_penalty,
        initial_cash=initial_cash,
        vec_path=vec_path,
        execution=costs,
    )
    try:
        model = algo_class(algo).load(str(policy_path), env=venv)
        ev = evaluate_pack(
            model=model,
            algo=algo,
            venv=venv,
            packed=packed,
            initial_cash=initial_cash,
            split_name=key,
            execution=costs,
        )
    finally:
        venv.close()

    run_id = meta.get("run_id") or policy_path.stem
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = (
        Path(out_dir)
        if out_dir
        else rl_simulations_dir() / f"sim_rl_{run_id}_{stamp}"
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
        "data_as_of": packs.get("data_as_of"),
        "window_start": ev["times"][0],
        "window_end": ev["times"][-1],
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
            "benchmark_ret": summary["benchmark_ret"],
            "benchmark_sharpe": summary["benchmark_sharpe"],
            "bankrupt": summary["bankrupt"],
            "trailing_year": summary["trailing_year"],
            "fees_paid": summary["fees_paid"],
            "overnight_paid": summary["overnight_paid"],
            "turnover": summary["turnover"],
            "execution": costs,
            "sim_dir": str(out),
        }
        if key == "val":
            meta[key]["stability_sharpe"] = summary["stability_sharpe"]
            meta[key]["windows"] = summary["windows"]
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
