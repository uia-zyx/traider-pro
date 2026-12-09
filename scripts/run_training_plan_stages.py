"""Execute remaining training-recommendation stages and write a results report.

Docker-only. Uses local data/checkpoints. Does not claim holdout is fresh.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.backtest.alpha_e2e import _build_scored_panel, _panel_to_frames, _slice_panel
from traider.portfolio.engine import PortfolioEngine, backtest_alpha_portfolio
from traider.rl.features import DEFAULT_TOP10, DEFAULT_TOP30, prepare_rl_packs
from traider.rl.trend import evaluate_action_path, ema_cross_actions
from traider.rl.trend_ensemble import ensemble_signal


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def stage0_trend_audit(data_dir: Path) -> dict[str, Any]:
    """Trend sleeves with financing / 2x costs / without SMLT&PLZL."""
    tickers = [t for t in DEFAULT_TOP30 if t not in {"SMLT", "PLZL"}][:12]
    rows: list[dict[str, Any]] = []
    for ticker in tickers:
        try:
            packs = prepare_rl_packs(
                ticker,
                data_dir,
                lookback_days=900,
                interval_minutes=60,
                holdout_months=6,
                val_months=3,
                use_alpha=False,
            )
        except Exception as e:
            rows.append({"ticker": ticker, "error": str(e)})
            continue
        test = packs.get("test")
        if test is None:
            continue
        full_close = packs["frame"]["close"].to_numpy(dtype=float)
        actions = ema_cross_actions(full_close, fast=24, slow=96)
        test_idx = packs["frame"].index.get_indexer(packs["test_df"].index)
        act = actions[test_idx]
        for label, fee, borrow, short in (
            ("base", 0.0003, 0.0, 0.0),
            ("fin20_10", 0.0003, 0.20, 0.10),
            ("fee_x2", 0.0006, 0.0, 0.0),
            ("fin_and_fee_x2", 0.0006, 0.20, 0.10),
        ):
            bt = evaluate_action_path(
                test,
                act,
                leverage=2.0,
                fee_rate=fee,
                overnight_borrow_rate=borrow,
                overnight_short_rate=short,
            )
            rows.append(
                {
                    "ticker": ticker,
                    "label": label,
                    "ret": bt.get("ret"),
                    "sharpe": bt.get("sharpe"),
                    "max_dd": bt.get("max_dd"),
                    "overnight_paid": bt.get("overnight_paid"),
                    "buy_hold_ret": bt.get("buy_hold_ret"),
                }
            )

    def book(label: str) -> dict[str, Any]:
        xs = [r for r in rows if r.get("label") == label and r.get("ret") is not None]
        if not xs:
            return {"n": 0}
        rets = np.array([float(r["ret"]) for r in xs], dtype=float)
        return {
            "n": int(len(xs)),
            "mean_ret": float(rets.mean()),
            "median_ret": float(np.median(rets)),
            "frac_positive": float(np.mean(rets > 0)),
            "tickers": [r["ticker"] for r in xs],
        }

    stressed = book("fin_and_fee_x2")
    return {
        "excluding": ["SMLT", "PLZL"],
        "rows": rows,
        "book_base": book("base"),
        "book_fin_fee_x2": stressed,
        "survives_stress": bool(
            stressed.get("n", 0) > 0
            and float(stressed.get("mean_ret") or -1) > 0
            and float(stressed.get("frac_positive") or 0) >= 0.5
        ),
    }


def stage1_trend_ensemble(data_dir: Path) -> dict[str, Any]:
    """Ensemble signal on top10 holdout with financing (no per-ticker selection)."""
    rows: list[dict[str, Any]] = []
    for ticker in DEFAULT_TOP10:
        try:
            packs = prepare_rl_packs(
                ticker,
                data_dir,
                lookback_days=1200,
                interval_minutes=60,
                holdout_months=6,
                val_months=3,
                use_alpha=False,
            )
        except Exception as e:
            rows.append({"ticker": ticker, "error": str(e)})
            continue
        test = packs.get("test")
        if test is None:
            continue
        close = packs["frame"]["close"].to_numpy(dtype=float)
        sig = ensemble_signal(close)
        actions = np.where(sig > 0.15, 4, np.where(sig < -0.15, 0, 2)).astype(np.int64)
        test_idx = packs["frame"].index.get_indexer(packs["test_df"].index)
        bt = evaluate_action_path(
            test,
            actions[test_idx],
            leverage=1.0,
            fee_rate=0.0003,
            overnight_borrow_rate=0.20,
            overnight_short_rate=0.10,
        )
        rows.append(
            {
                "ticker": ticker,
                "ret": bt.get("ret"),
                "ann_ret": bt.get("ann_ret"),
                "sharpe": bt.get("sharpe"),
                "max_dd": bt.get("max_dd"),
                "buy_hold_ret": bt.get("buy_hold_ret"),
                "overnight_paid": bt.get("overnight_paid"),
                "beat_bh": bool(
                    bt.get("ret") is not None
                    and bt.get("buy_hold_ret") is not None
                    and float(bt["ret"]) > float(bt["buy_hold_ret"])
                ),
            }
        )
    ok = [r for r in rows if r.get("ret") is not None]
    rets = [float(r["ret"]) for r in ok]
    return {
        "n_tickers": len(ok),
        "mean_ret": float(np.mean(rets)) if rets else None,
        "median_ret": float(np.median(rets)) if rets else None,
        "frac_positive": float(np.mean(np.array(rets) > 0)) if rets else None,
        "frac_beat_bh": float(np.mean([r["beat_bh"] for r in ok])) if ok else None,
        "rows": rows,
    }


def stage2_alpha_neutral(data_dir: Path, model_path: Path) -> dict[str, Any]:
    tickers = list(DEFAULT_TOP30)
    panel = _build_scored_panel(model_path, data_dir, tickers, lookback_days=900)
    cut = panel.index.max() - pd.DateOffset(months=6)
    end = cut
    start = end - pd.DateOffset(months=6)
    window = _slice_panel(panel, start, end)
    frames, scores = _panel_to_frames(window)
    tickers_ok = [t for t in tickers if t in frames and t in scores]
    out: dict[str, Any] = {}
    for mode, eng in (
        (
            "topk",
            PortfolioEngine(
                rank_mode=True,
                equal_weight=True,
                topk_long=2,
                topk_short=1,
                leverage=1.0,
                ignore_regime=True,
                weight_mode="topk",
                rebalance_every=54,
                fee_rate=0.0003,
            ),
        ),
        (
            "z_sigma",
            PortfolioEngine(
                weight_mode="z_sigma",
                leverage=1.0,
                max_w=0.25,
                ignore_regime=True,
                rebalance_every=54,
                fee_rate=0.0003,
                weight_eps=0.10,
                allow_short=True,
            ),
        ),
        (
            "z_sigma_fee_x2",
            PortfolioEngine(
                weight_mode="z_sigma",
                leverage=1.0,
                max_w=0.25,
                ignore_regime=True,
                rebalance_every=54,
                fee_rate=0.0006,
                slippage=0.0002,
                weight_eps=0.10,
                allow_short=True,
            ),
        ),
    ):
        try:
            res = backtest_alpha_portfolio(
                frames, scores, tickers=tickers_ok, engine=eng
            )
            phase: dict[str, Any] = {}
            if mode.startswith("z_sigma"):
                for off in (0, 18, 36):
                    eng2 = PortfolioEngine(
                        weight_mode="z_sigma",
                        leverage=1.0,
                        max_w=0.25,
                        ignore_regime=True,
                        rebalance_every=54,
                        rebalance_offset=off,
                        fee_rate=eng.fee_rate,
                        slippage=eng.slippage,
                        weight_eps=0.10,
                    )
                    r2 = backtest_alpha_portfolio(
                        frames, scores, tickers=tickers_ok, engine=eng2
                    )
                    phase[str(off)] = r2.get("ret")
            out[mode] = {
                "ret": res.get("ret"),
                "ann_ret": res.get("ann_ret"),
                "sharpe": res.get("sharpe"),
                "max_dd": res.get("max_dd"),
                "n_trades": res.get("n_trades"),
                "phase_rets": phase,
            }
        except Exception as e:
            out[mode] = {"error": str(e)}
    return {
        "window": {"start": str(start), "end": str(end)},
        "model": str(model_path),
        "results": out,
    }


def stage2_rank_z_sigma(data_dir: Path, model_path: Path) -> dict[str, Any]:
    """Same pre-holdout window as stage2, but scores from ranking alpha v3."""
    return stage2_alpha_neutral(data_dir, model_path)


def stage4_direct_policy_smoke() -> dict[str, Any]:
    from traider.rl.direct_policy import DirectPolicyNet, train_direct_policy

    rng = np.random.default_rng(0)
    t, n, d = 400, 10, 4
    feats = rng.normal(size=(t, n, d))
    rets = 0.008 * feats[:, :, 0] + rng.normal(0, 0.003, size=(t, n))
    net = DirectPolicyNet(n_features=d, hidden=16, seed=0)
    before = net.batch_sharpe(feats, rets)
    after = train_direct_policy(net, feats, rets, steps=60, lr=0.05)["sharpe"]
    return {"sharpe_before": before, "sharpe_after": after, "improved": after >= before}


def main() -> None:
    data_dir = Path("data")
    out_dir = Path("logs/training_plan_run")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path("docs/reports/2026-12-03-plan-execution-results.md")

    print(json.dumps({"event": "start", "at": _utc()}), flush=True)
    payload: dict[str, Any] = {"created_at": _utc()}

    print(json.dumps({"event": "stage0"}), flush=True)
    payload["stage0_trend"] = stage0_trend_audit(data_dir)

    print(json.dumps({"event": "stage1"}), flush=True)
    payload["stage1_trend_ensemble"] = stage1_trend_ensemble(data_dir)

    model = Path("checkpoints/alpha/alpha_v2.joblib")
    if model.exists():
        print(json.dumps({"event": "stage2"}), flush=True)
        payload["stage2_alpha"] = stage2_alpha_neutral(data_dir, model)
    else:
        payload["stage2_alpha"] = {"error": "missing alpha_v2.joblib"}

    print(json.dumps({"event": "stage4_direct"}), flush=True)
    payload["stage4_direct_policy_smoke"] = stage4_direct_policy_smoke()

    rank_path = Path("checkpoints/alpha/alpha_rank_v3.joblib")
    try:
        from traider.alpha.train_rank import train_alpha_rank

        print(json.dumps({"event": "stage2_rank_train"}), flush=True)
        rank = train_alpha_rank(
            list(DEFAULT_TOP10),
            data_dir,
            Path("checkpoints/alpha"),
            lookback_days=900,
            horizon=54,
            holdout_months=6,
            n_splits=4,
            run_name="alpha_rank_v3",
        )
        payload["stage2_rank"] = rank.metrics
        rank_path = Path(rank.model_path)
    except Exception as e:
        payload["stage2_rank"] = {"error": str(e)}

    if rank_path.exists():
        print(json.dumps({"event": "stage2_rank_z_sigma"}), flush=True)
        payload["stage2_rank_z_sigma"] = stage2_rank_z_sigma(data_dir, rank_path)
    else:
        payload["stage2_rank_z_sigma"] = {"error": "missing alpha_rank_v3.joblib"}

    try:
        from traider.alpha.nested_wf_rank import run_nested_wf_rank

        print(json.dumps({"event": "stage1_nested_wf"}), flush=True)
        # Smoke: first few folds only; full 15+ months via scripts/run_nested_wf_rank.py
        payload["stage1_nested_wf"] = run_nested_wf_rank(
            list(DEFAULT_TOP10),
            data_dir,
            lookback_days=900,
            max_folds=3,
            exclude_holdout_from="2026-06-01",
        )
    except Exception as e:
        payload["stage1_nested_wf"] = {"error": str(e)}

    # Paper-trade / orderbook infra smoke + WS recorder hook
    from traider.live.orderbook_recorder import append_snapshot

    ob_path = append_snapshot(
        Path("logs"),
        "SBER",
        {"bids": [[1.0, 1.0]], "asks": [[1.1, 1.0]], "source": "plan_smoke"},
    )
    payload["stage5_orderbook_smoke"] = {"path": str(ob_path)}
    try:
        from traider.broker.bcs.session import BcsLiveSession

        sess = BcsLiveSession()
        sess.enable_orderbook_recording("logs")
        payload["stage5_ws_recorder"] = {
            "record_root": sess.feed.record_root,
            "wired": sess.feed.record_root == "logs",
        }
    except Exception as e:
        payload["stage5_ws_recorder"] = {"error": str(e)}

    (out_dir / "latest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    s0 = payload.get("stage0_trend") or {}
    s1 = payload.get("stage1_trend_ensemble") or {}
    s2 = payload.get("stage2_alpha") or {}
    s2r = payload.get("stage2_rank") or {}
    s2rz = payload.get("stage2_rank_z_sigma") or {}
    s1n = payload.get("stage1_nested_wf") or {}
    s4 = payload.get("stage4_direct_policy_smoke") or {}
    lines = [
        "# Plan execution results — 2026-12-03",
        "",
        f"Generated: `{payload['created_at']}`",
        "",
        "All jobs ran in Docker. June–Dec 2026 holdout remains burned;",
        "stage-2 uses a pre-holdout 6-month window as a development check.",
        "",
        "## Stage 0 — trend stress (ex-SMLT/PLZL)",
        "",
        f"- base: `{json.dumps(s0.get('book_base'), ensure_ascii=False)}`",
        f"- fin+fee×2: `{json.dumps(s0.get('book_fin_fee_x2'), ensure_ascii=False)}`",
        f"- survives_stress: **{s0.get('survives_stress')}**",
        "",
        "## Stage 1 — trend ensemble (top10 holdout, financing on)",
        "",
        f"- mean_ret={s1.get('mean_ret')} median={s1.get('median_ret')} "
        f"frac+= {s1.get('frac_positive')} beat_bh={s1.get('frac_beat_bh')}",
        "",
        "## Stage 1b — nested WF smoke (max 3 folds, pre-holdout)",
        "",
        f"- n_folds={s1n.get('n_folds')} mean_sharpe={s1n.get('mean_sharpe')} "
        f"mean_ret={s1n.get('mean_ret')} mean_ic={s1n.get('mean_test_rank_ic')} "
        f"sharpe_ge_1={s1n.get('criterion_sharpe_ge_1')}",
        "",
        "## Stage 2 — alpha_v2 topk vs z_sigma",
        "",
        f"- window: `{s2.get('window')}` model=`{s2.get('model')}`",
        f"- results: `{json.dumps(s2.get('results'), ensure_ascii=False)}`",
        "",
        "## Stage 2b — ranking alpha v3 train",
        "",
        f"- `{json.dumps(s2r, ensure_ascii=False)[:2000]}`",
        "",
        "## Stage 2c — rank scores → z_sigma",
        "",
        f"- window: `{s2rz.get('window')}` model=`{s2rz.get('model')}`",
        f"- results: `{json.dumps(s2rz.get('results'), ensure_ascii=False)}`",
        "",
        "## Stage 4 smoke — direct policy",
        "",
        f"- `{s4}`",
        "",
        "## Stage 5 smoke — orderbook recorder + BCS WS hook",
        "",
        f"- recorder: `{payload.get('stage5_orderbook_smoke')}`",
        f"- ws_hook: `{payload.get('stage5_ws_recorder')}`",
        "",
        "## Remaining / not claimed done",
        "",
        "- Full nested walk-forward ≥15 test months (`scripts/run_nested_wf_rank.py` without `--max-folds`).",
        "- 4–8 weeks forward paper trading before leverage selection.",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"event": "done", "report": str(report_path)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
