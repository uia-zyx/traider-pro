"""Train a roster of RL agents on one or many tickers and rank results.

Model selection uses the validation split only. The frozen test split is
evaluated and reported for every agent but never influences ranking, sleeve
admission or portfolio weights.
"""
from __future__ import annotations

import json
import logging
import re
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.eval.metrics import summarize_equity_path, trailing_year_performance
from traider.logutil import rl_simulations_dir
from traider.rl.algorithms import AgentSpec, default_agent_roster
from traider.rl.backtest import backtest_policy
from traider.rl.evaluation import holdout_fields, leaderboard_row, validation_fields
from traider.rl.execution import bar_clock, execution_options
from traider.rl.features import DEFAULT_TOP10, DEFAULT_TOP30, prepare_rl_packs
from traider.rl.selection import finite_metric, passes_val_filter, select_sleeves, val_rank_key
from traider.rl.train import train_agent
from traider.rl.trend import evaluate_trend_sleeves

logger = logging.getLogger(__name__)

UNIVERSES = {"top10": DEFAULT_TOP10, "top30": DEFAULT_TOP30}
MIN_TIMESTEPS = 12_000  # floor when scaling the roster down for smoke runs


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _scale_roster(roster: list[AgentSpec], timesteps_scale: float) -> list[AgentSpec]:
    if timesteps_scale == 1.0:
        return roster
    return [
        replace(s, total_timesteps=max(MIN_TIMESTEPS, int(s.total_timesteps * timesteps_scale)))
        for s in roster
    ]


def _train_one(
    spec: AgentSpec,
    *,
    ticker: str,
    packs: dict[str, Any],
    data_dir: Path,
    out_dir: Path,
    lookback_days: int,
    interval_minutes: int,
    holdout_months: int,
    val_months: int,
    run_id: str,
    n_envs: int,
    select_checkpoint: bool,
    execution: dict[str, float],
) -> dict[str, Any]:
    row = leaderboard_row(
        ticker, run_id, agent=spec.name, algo=spec.algo, seed=spec.seed, leverage=spec.leverage,
    )
    try:
        train_meta = train_agent(
            spec,
            ticker=ticker,
            data_dir=data_dir,
            out_dir=out_dir,
            lookback_days=lookback_days,
            interval_minutes=interval_minutes,
            holdout_months=holdout_months,
            val_months=val_months,
            run_id=run_id,
            n_envs=n_envs,
            packs=packs,
            execution=execution,
            select_checkpoint=select_checkpoint,
        )
    except Exception as exc:
        logger.exception("train failed run_id=%s", run_id)
        row["error"] = f"train: {exc}"
        return row

    policy = Path(train_meta["policy_path"])
    row["policy"] = str(policy)
    row["selected_timesteps"] = train_meta["selected_timesteps"]
    row["checkpoint_validation"] = train_meta["checkpoint_validation"]

    def _evaluate(split: str) -> dict[str, Any]:
        sim_name = f"sim_{run_id}" if split == "test" else f"sim_{split}_{run_id}"
        return backtest_policy(
            policy_path=policy,
            data_dir=data_dir,
            out_dir=rl_simulations_dir() / sim_name,
            split=split,
            packs=packs,
        )

    try:
        row.update(validation_fields(_evaluate("val")))
    except Exception as exc:
        logger.exception("val failed run_id=%s", run_id)
        row["error"] = f"val: {exc}"
        return row

    # Frozen test: reported only, never used for selection.
    try:
        bt = _evaluate("test")
    except Exception as exc:
        logger.exception("test failed run_id=%s", run_id)
        row["error"] = f"test: {exc}"
        return row

    row.update(holdout_fields(bt))
    return row


def build_portfolio(
    rows: list[dict[str, Any]],
    *,
    out_dir: Path,
    stamp: str,
    initial_cash: float = 1_000_000.0,
) -> dict[str, Any]:
    """Form the frozen-test portfolio from the validation-selected sleeves."""
    curves: list[pd.Series] = []
    used: list[tuple[dict[str, Any], float]] = []
    for row, weight in select_sleeves(rows):
        sim_dir = row.get("sim_dir")
        eq_path = Path(sim_dir) / "equity.parquet" if sim_dir else None
        if eq_path is None or not eq_path.is_file():
            return {
                "ok": False,
                "error": f"holdout equity missing for selected sleeve {row['ticker']}",
                "n_tickers": 0,
            }
        df = pd.read_parquet(eq_path)
        s = df.set_index("time")["equity"].astype(float).sort_index()
        if s.empty or not s.index.is_unique or not np.isfinite(s).all() or s.iloc[0] <= 0:
            return {"ok": False, "error": f"invalid holdout equity for {row['ticker']}", "n_tickers": 0}
        curves.append((s / float(s.iloc[0])).rename(row["ticker"]))
        used.append((row, weight))

    n_candidates = len({r["ticker"] for r in rows})
    if not curves:
        return {
            "ok": False,
            "error": "no sleeve passed the validation filter",
            "n_tickers": 0,
            "skipped": n_candidates,
        }

    weights = np.array([w for _, w in used], dtype=np.float64)
    weights /= weights.sum()
    last_common_time = min(curve.index[-1] for curve in curves)
    panel = pd.concat(curves, axis=1).sort_index().ffill().dropna(how="any").loc[:last_common_time]
    if len(panel) < 2 or (panel.iloc[0] <= 0).any():
        return {
            "ok": False,
            "error": "empty aligned portfolio panel",
            "n_tickers": 0,
            "skipped": n_candidates,
        }

    sleeve_rets = panel.pct_change(fill_method=None).fillna(0.0)
    port_ret = sleeve_rets.to_numpy() @ weights
    equity = pd.Series((1.0 + port_ret).cumprod() * initial_cash, index=panel.index)
    times = [int(t) for t in equity.index.tolist()]
    _, days = bar_clock(pd.to_datetime(times, unit="s", utc=True))
    values = equity.to_numpy(dtype=np.float64)
    metrics = summarize_equity_path(values, times=times, day_ids=days, initial_capital=initial_cash)
    trailing_year = trailing_year_performance(values, days, initial_capital=initial_cash)
    bh = [(float(r["buy_hold_ret"]), w) for (r, w) in used if finite_metric(r.get("buy_hold_ret"))]
    bh_w = sum(w for _, w in bh)
    bh_weighted = sum(x * w for x, w in bh) / bh_w if bh_w > 0 else None

    out = out_dir / f"portfolio_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"time": times, "equity": equity.to_numpy()}).to_parquet(out / "equity.parquet")
    summary = {
        "ok": True,
        "kind": "rl_portfolio",
        "selection": "val_only",
        "weighting": "synthetic equal-weight blend of top validation-ranked sleeves",
        "synthetic": True,
        "portfolio_rebalance_costs_included": False,
        "trailing_year": trailing_year,
        "n_tickers": len(used),
        "tickers": [r["ticker"] for r, _ in used],
        "skipped": n_candidates - len(used),
        "agents": [
            {
                **{
                    k: r.get(k)
                    for k in (
                        "ticker",
                        "agent",
                        "algo",
                        "leverage",
                        "val_ret",
                        "val_sharpe",
                        "val_buy_hold_ret",
                        "ret",
                        "ann_ret",
                        "policy",
                    )
                },
                "weight": float(w),
            }
            for (r, _), w in zip(used, weights)
        ],
        "buy_hold_avg_ret": bh_weighted,
        "out_dir": str(out),
        "created_at": _utc(),
        **metrics,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _resolve_tickers(cfg: dict[str, Any]) -> list[str]:
    if "tickers" in cfg:
        names = cfg["tickers"]
        if not isinstance(names, list) or not names:
            raise ValueError("tickers must be a non-empty list of symbols")
    elif cfg.get("ticker"):
        names = [cfg["ticker"]]
    else:
        universe = str(cfg.get("universe") or "top10").lower()
        if universe not in UNIVERSES:
            raise ValueError(f"unknown universe {universe!r} (use one of {sorted(UNIVERSES)})")
        names = UNIVERSES[universe]
    tickers = list(dict.fromkeys(str(name).strip().upper() for name in names))
    if not all(re.fullmatch(r"[A-Z0-9][A-Z0-9_.-]{0,31}", ticker) for ticker in tickers):
        raise ValueError("invalid MOEX ticker symbol")
    return tickers


def run_sweep(cfg: dict[str, Any]) -> dict[str, Any]:
    data_dir = Path(cfg.get("data_dir") or "data")
    out_dir = Path(cfg.get("out_dir") or "checkpoints/rl")
    out_dir.mkdir(parents=True, exist_ok=True)

    tickers = _resolve_tickers(cfg)
    n_models = max(1, int(cfg.get("n_models") or 10))
    lookback_days = int(cfg.get("lookback_days") or 900)
    interval_minutes = int(cfg.get("interval_minutes") or 60)
    holdout_months = int(cfg.get("holdout_months", 6))
    val_months = int(cfg.get("val_months", 3))
    timesteps_scale = float(cfg.get("timesteps_scale", 1.0))
    if not finite_metric(timesteps_scale) or timesteps_scale <= 0:
        raise ValueError("timesteps_scale must be positive and finite")
    if holdout_months <= 0 or val_months <= 0:
        raise ValueError("RL sweep requires positive validation and holdout months")
    execution = execution_options(cfg.get("execution"), training=True)
    n_envs = int(cfg.get("n_envs") or 2)
    use_alpha = bool(cfg.get("use_alpha", True))
    select_checkpoint = bool(cfg.get("select_checkpoint", True))
    per_ticker_models = cfg.get("per_ticker_models")
    if per_ticker_models is None:
        per_ticker_models = n_models if len(tickers) == 1 else min(n_models, 3)
    per_ticker_models = max(1, int(per_ticker_models))

    roster = _scale_roster(default_agent_roster(per_ticker_models), timesteps_scale)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    logger.info(
        "sweep start tickers=%d agents_per_ticker=%d stamp=%s scale=%s val_months=%d alpha=%s",
        len(tickers),
        len(roster),
        stamp,
        timesteps_scale,
        val_months,
        use_alpha,
    )

    rows: list[dict[str, Any]] = []
    for ticker in tickers:
        try:
            packs = prepare_rl_packs(
                ticker,
                data_dir,
                lookback_days=lookback_days,
                interval_minutes=interval_minutes,
                holdout_months=holdout_months,
                val_months=val_months,
                use_alpha=use_alpha,
            )
        except Exception as exc:
            logger.exception("data prep failed ticker=%s", ticker)
            for i, spec in enumerate(roster):
                row = leaderboard_row(
                    ticker, f"{ticker.lower()}_{spec.name}_{stamp}_{i:02d}",
                    agent=spec.name, algo=spec.algo, seed=spec.seed, leverage=spec.leverage,
                )
                row["error"] = f"data: {exc}"
                rows.append(row)
            continue

        for i, spec in enumerate(roster):
            run_id = f"{ticker.lower()}_{spec.name}_{stamp}_{i:02d}"
            logger.info("agent %d/%d ticker=%s run_id=%s", i + 1, len(roster), ticker, run_id)
            row = _train_one(
                spec,
                ticker=ticker,
                packs=packs,
                data_dir=data_dir,
                out_dir=out_dir,
                lookback_days=lookback_days,
                interval_minutes=interval_minutes,
                holdout_months=holdout_months,
                val_months=val_months,
                run_id=run_id,
                n_envs=n_envs,
                select_checkpoint=select_checkpoint,
                execution=execution,
            )
            rows.append(row)
            logger.info(
                "agent done run_id=%s val_ret=%s val_bh=%s val_sharpe=%s test_ret=%s error=%s",
                run_id,
                row["val_ret"],
                row["val_buy_hold_ret"],
                row["val_sharpe"],
                row["ret"],
                row["error"],
            )

        # Fast causal trend sleeves (no training) — compete for portfolio slots.
        try:
            trend_rows = evaluate_trend_sleeves(
                packs, ticker=ticker, stamp=stamp, execution=execution
            )
            rows.extend(trend_rows)
            for tr in trend_rows:
                logger.info(
                    "trend done run_id=%s val_ret=%s val_sharpe=%s test_ret=%s n_trades=%s",
                    tr.get("run_id"),
                    tr.get("val_ret"),
                    tr.get("val_sharpe"),
                    tr.get("ret"),
                    tr.get("n_trades"),
                )
        except Exception:
            logger.exception("trend sleeves failed ticker=%s", ticker)

    # Leaderboard: val-ranked; test columns are informational.
    ranked = sorted(rows, key=val_rank_key, reverse=True)
    admitted = [row for row in ranked if passes_val_filter(row)]
    selected_ids = {row["run_id"] for row, _ in select_sleeves(admitted)}
    for i, row in enumerate(ranked):
        row["rank"] = i + 1
        row["selected"] = row["run_id"] in selected_ids

    best_per_ticker: list[dict[str, Any]] = []
    for ticker in tickers:
        scored = [r for r in admitted if r["ticker"] == ticker]
        if scored:
            best_per_ticker.append(scored[0])

    portfolio = build_portfolio(rows, out_dir=rl_simulations_dir(), stamp=stamp)

    coverage = _ticker_coverage(tickers, ranked, portfolio, len(roster))
    sb3_completed = any(row["policy"] and row["val_ok"] and row["test_ok"] for row in rows)
    best = admitted[0] if admitted else None
    best_policy = next((row for row in admitted if row.get("policy")), None)
    leaderboard = {
        "ok": sb3_completed,
        "error": None if sb3_completed else "no RL agent completed validation and holdout",
        "selection": "validation_only",
        "execution": execution,
        "tickers": tickers,
        "n_tickers": len(tickers),
        "coverage": coverage,
        "n_models": len(ranked),
        "per_ticker_models": len(roster),
        "val_months": val_months,
        "use_alpha": use_alpha,
        "created_at": _utc(),
        "stamp": stamp,
        "best": best,
        "best_policy": best_policy,
        "best_per_ticker": best_per_ticker,
        "portfolio": portfolio,
        "models": ranked,
    }
    _save_pointer(out_dir / "best.json", best_policy if sb3_completed else None)
    _save_pointer(out_dir / "portfolio_best.json", portfolio if portfolio.get("ok") else None)
    _save_pointer(out_dir / "leaderboard.json", leaderboard)
    return leaderboard


def _ticker_coverage(
    tickers: list[str], rows: list[dict[str, Any]], portfolio: dict[str, Any], planned_agents: int,
) -> list[dict[str, Any]]:
    included = set(portfolio.get("tickers", [])) if portfolio.get("ok") else set()
    coverage: list[dict[str, Any]] = []
    for ticker in tickers:
        candidates = [row for row in rows if row["ticker"] == ticker]
        agents = [row for row in candidates if row["algo"] != "trend"]
        admitted = sum(passes_val_filter(row) for row in candidates)
        selected = any(row["selected"] for row in candidates)
        if ticker in included:
            exclusion = None
        elif selected:
            exclusion = "holdout_unavailable"
        elif admitted:
            exclusion = "portfolio_limit"
        elif any(row["val_ok"] for row in candidates):
            exclusion = "validation_filter"
        else:
            exclusion = "no_validation"
        coverage.append({
            "ticker": ticker,
            "requested_agents": planned_agents,
            "trained_agents": sum(row.get("policy") is not None for row in agents),
            "validated_agents": sum(row["val_ok"] for row in agents),
            "holdout_agents": sum(row["test_ok"] for row in agents),
            "trend_candidates": len(candidates) - len(agents),
            "admitted_candidates": admitted,
            "portfolio_selected": selected,
            "portfolio_included": ticker in included,
            "exclusion": exclusion,
        })
    return coverage


def _save_pointer(path: Path, payload: dict[str, Any] | None) -> None:
    if payload is None:
        path.unlink(missing_ok=True)
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
