"""Train a roster of RL agents on one or many tickers and rank results.

Model selection uses the validation split only. The frozen test split is
evaluated and reported for every agent but never influences ranking, sleeve
admission or portfolio weights.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.eval.metrics import summarize_equity_path
from traider.rl.algorithms import AgentSpec, default_agent_roster
from traider.rl.backtest import backtest_policy
from traider.rl.features import DEFAULT_TOP10, DEFAULT_TOP30, prepare_rl_packs
from traider.rl.train import train_agent
from traider.rl.trend import evaluate_trend_sleeves

logger = logging.getLogger(__name__)

UNIVERSES = {"top10": DEFAULT_TOP10, "top30": DEFAULT_TOP30}
MIN_TIMESTEPS = 12_000  # floor when scaling the roster down for smoke runs

_VAL_KEYS = ("val_ret", "val_sharpe", "val_buy_hold_ret")
# Reject lucky one-shot holds and extreme drawdowns seen on validation.
MIN_VAL_TRADES = 5
MAX_VAL_DD = -0.35
TOP_SLEEVES = 6


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _scale_roster(roster: list[AgentSpec], timesteps_scale: float) -> list[AgentSpec]:
    if timesteps_scale == 1.0:
        return roster
    return [
        replace(s, total_timesteps=max(MIN_TIMESTEPS, int(s.total_timesteps * timesteps_scale)))
        for s in roster
    ]


def _empty_row(spec: AgentSpec, ticker: str, run_id: str) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "ticker": ticker,
        "agent": spec.name,
        "algo": spec.algo,
        "seed": spec.seed,
        "leverage": spec.leverage,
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


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def val_rank_key(row: dict[str, Any]) -> tuple[float, float, float]:
    """Validation-only ordering: trade-adjusted Sharpe, then val return.

    Trade adjustment down-weights lucky one-hold Sharpe spikes without using
    the frozen test split.
    """
    sharpe, ret = row.get("val_sharpe"), row.get("val_ret")
    n_trades = row.get("val_n_trades")
    trade_factor = 1.0
    if _finite(n_trades):
        trade_factor = math.sqrt(min(max(float(n_trades), 1.0), 40.0) / 40.0)
    adj = (float(sharpe) * trade_factor) if _finite(sharpe) else -math.inf
    return (
        adj,
        float(ret) if _finite(ret) else -math.inf,
        float(n_trades) if _finite(n_trades) else -math.inf,
    )


def passes_val_filter(row: dict[str, Any]) -> bool:
    """Sleeve admission on validation only.

    Requires positive val return that beats val buy&hold, Sharpe > 0, enough
    action changes (rejects stuck one-trade holds), and capped val drawdown.
    """
    if not row.get("ok") or not row.get("sim_dir"):
        return False
    if not all(_finite(row.get(k)) for k in _VAL_KEYS):
        return False
    n_trades = row.get("val_n_trades")
    max_dd = row.get("val_max_dd")
    if not _finite(n_trades) or int(n_trades) < MIN_VAL_TRADES:
        return False
    if not _finite(max_dd) or float(max_dd) < MAX_VAL_DD:
        return False
    return (
        row["val_ret"] > 0.0
        and row["val_ret"] > row["val_buy_hold_ret"]
        and row["val_sharpe"] > 0.0
    )


def select_sleeves(rows: list[dict[str, Any]]) -> list[tuple[dict[str, Any], float]]:
    """Best val-ranked admissible agent per ticker, equal-weighted top sleeves.

    Equal weights reduce concentration on noisy extreme val Sharpe. Ranking
    still uses validation metrics only; returns [] when nothing is admissible.
    """
    best: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not passes_val_filter(row):
            continue
        cur = best.get(row["ticker"])
        if cur is None or val_rank_key(row) > val_rank_key(cur):
            best[row["ticker"]] = row
    chosen = sorted(best.values(), key=val_rank_key, reverse=True)[:TOP_SLEEVES]
    if not chosen:
        return []
    w = 1.0 / float(len(chosen))
    return [(r, w) for r in chosen]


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
) -> dict[str, Any]:
    row = _empty_row(spec, ticker, run_id)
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
        )
    except Exception as exc:
        logger.exception("train failed run_id=%s", run_id)
        row["error"] = f"train: {exc}"
        return row

    policy = Path(train_meta["policy_path"])
    row["policy"] = str(policy)

    def _evaluate(split: str) -> dict[str, Any]:
        sim_name = f"sim_{run_id}" if split == "test" else f"sim_{split}_{run_id}"
        return backtest_policy(
            policy_path=policy,
            data_dir=data_dir,
            out_dir=Path("logs/simulations") / sim_name,
            split=split,
            packs=packs,
        )

    try:
        val_bt = _evaluate("val")
        row["val_ret"] = val_bt.get("ret")
        row["val_sharpe"] = val_bt.get("sharpe")
        row["val_buy_hold_ret"] = val_bt.get("buy_hold_ret")
        row["val_n_trades"] = val_bt.get("n_trades")
        row["val_max_dd"] = val_bt.get("max_dd")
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

    row.update(
        {
            "ok": bool(bt.get("ok")),
            "ret": bt.get("ret"),
            "ann_ret": bt.get("ann_ret"),
            "max_dd": bt.get("max_dd"),
            "sharpe": bt.get("sharpe"),
            "n_trades": bt.get("n_trades"),
            "n_orders": bt.get("n_orders"),
            "buy_hold_ret": bt.get("buy_hold_ret"),
            "sim_dir": bt.get("out_dir"),
            "error": bt.get("error"),
        }
    )
    return row


def build_portfolio(
    rows: list[dict[str, Any]],
    *,
    out_dir: Path,
    stamp: str,
    initial_cash: float = 1_000_000.0,
) -> dict[str, Any]:
    """Val-selected, val-Sharpe-weighted book of per-ticker test equity curves.

    Sleeve choice and weights come from validation metrics (see ``select_sleeves``);
    the curves themselves are the frozen-test equity paths. Weights are held
    constant (rebalanced every bar).
    """
    curves: list[pd.Series] = []
    used: list[tuple[dict[str, Any], float]] = []
    for row, weight in select_sleeves(rows):
        eq_path = Path(row["sim_dir"]) / "equity.parquet"
        if not eq_path.exists():
            logger.warning("missing equity curve for %s: %s", row["ticker"], eq_path)
            continue
        df = pd.read_parquet(eq_path)
        s = df.set_index("time")["equity"].astype(float)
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
    panel = pd.concat(curves, axis=1).sort_index().ffill().dropna(how="any")
    if panel.empty:
        return {
            "ok": False,
            "error": "empty aligned portfolio panel",
            "n_tickers": 0,
            "skipped": n_candidates,
        }

    sleeve_rets = panel.pct_change().fillna(0.0)
    port_ret = sleeve_rets.to_numpy() @ weights
    equity = pd.Series((1.0 + port_ret).cumprod() * initial_cash, index=panel.index)
    times = [int(t) for t in equity.index.tolist()]
    metrics = summarize_equity_path(
        equity.to_numpy(dtype=np.float64), times=times, initial_capital=initial_cash
    )
    bh = [(float(r["buy_hold_ret"]), w) for (r, w) in used if _finite(r.get("buy_hold_ret"))]
    bh_w = sum(w for _, w in bh)
    bh_weighted = sum(x * w for x, w in bh) / bh_w if bh_w > 0 else None

    out = out_dir / f"portfolio_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"time": times, "equity": equity.to_numpy()}).to_parquet(out / "equity.parquet")
    summary = {
        "ok": True,
        "kind": "rl_portfolio",
        "selection": "val_only",
        "weighting": "equal top-K by trade-adjusted val Sharpe, constant, rebalanced per bar",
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
    if cfg.get("tickers"):
        return [str(t).upper() for t in cfg["tickers"]]
    if cfg.get("ticker"):
        return [str(cfg["ticker"]).upper()]
    universe = str(cfg.get("universe") or "top10").lower()
    if universe not in UNIVERSES:
        raise ValueError(f"unknown universe {universe!r} (use one of {sorted(UNIVERSES)})")
    return list(UNIVERSES[universe])


def run_sweep(cfg: dict[str, Any]) -> dict[str, Any]:
    data_dir = Path(cfg.get("data_dir") or "data")
    out_dir = Path(cfg.get("out_dir") or "checkpoints/rl")
    out_dir.mkdir(parents=True, exist_ok=True)

    tickers = _resolve_tickers(cfg)
    n_models = max(1, int(cfg.get("n_models") or 10))
    lookback_days = int(cfg.get("lookback_days") or 900)
    interval_minutes = int(cfg.get("interval_minutes") or 60)
    holdout_months = int(cfg.get("holdout_months") or 6)
    val_months = int(cfg.get("val_months") or 3)
    timesteps_scale = float(cfg.get("timesteps_scale") or 1.0)
    n_envs = int(cfg.get("n_envs") or 2)
    use_alpha = bool(cfg.get("use_alpha", True))
    per_ticker_models = cfg.get("per_ticker_models")
    if per_ticker_models is None:
        per_ticker_models = n_models if len(tickers) == 1 else min(n_models, 3)
    per_ticker_models = max(1, int(per_ticker_models))

    roster = _scale_roster(default_agent_roster(per_ticker_models), timesteps_scale)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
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
                row = _empty_row(spec, ticker, f"{ticker.lower()}_{spec.name}_{stamp}_{i:02d}")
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
                packs, ticker=ticker, stamp=stamp, out_root=out_dir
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
    for i, row in enumerate(ranked):
        row["rank"] = i + 1

    best_per_ticker: list[dict[str, Any]] = []
    for ticker in tickers:
        scored = [r for r in ranked if r["ticker"] == ticker and _finite(r.get("val_sharpe"))]
        if scored:
            best_per_ticker.append(scored[0])

    portfolio = build_portfolio(rows, out_dir=out_dir, stamp=stamp)

    leaderboard = {
        "ok": True,
        "tickers": tickers,
        "n_tickers": len(tickers),
        "n_models": len(ranked),
        "per_ticker_models": len(roster),
        "val_months": val_months,
        "use_alpha": use_alpha,
        "created_at": _utc(),
        "stamp": stamp,
        "best": ranked[0] if ranked else None,
        "best_per_ticker": best_per_ticker,
        "portfolio": portfolio,
        "models": ranked,
    }
    (out_dir / "leaderboard.json").write_text(
        json.dumps(leaderboard, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if ranked:
        (out_dir / "best.json").write_text(
            json.dumps(ranked[0], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    portfolio_path = out_dir / "portfolio_best.json"
    if portfolio.get("ok"):
        portfolio_path.write_text(
            json.dumps(portfolio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    else:
        portfolio_path.unlink(missing_ok=True)  # never leave a stale book from an older run
    return leaderboard
