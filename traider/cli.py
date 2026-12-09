"""Traider CLI — alpha portfolio + single-ticker RL."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main(argv: list[str] | None = None) -> int | None:
    p = argparse.ArgumentParser(
        prog="traider",
        description="Traider: MOEX alpha + single-ticker RL",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    uni_p = sub.add_parser("screen-universe", help="Screen liquid tickers → JSON")
    uni_p.add_argument("--out", type=str, default="configs/universe_liquid.json")
    uni_p.add_argument("--max-names", type=int, default=40)
    uni_p.add_argument("--min-median-volume", type=float, default=30_000.0)

    sp_p = sub.add_parser("screen-speculate", help="Rank MOEX names for speculation → JSON")
    sp_p.add_argument("--out", type=str, default="configs/universe_speculate.json")
    sp_p.add_argument("--top-n", type=int, default=15)
    sp_p.add_argument("--min-median-volume", type=float, default=20_000.0)
    sp_p.add_argument("--min-bars", type=int, default=800)
    sp_p.add_argument("--interval", type=str, default="1h", choices=("1h", "1d"))
    sp_p.add_argument("--min-valtoday", type=float, default=5_000_000.0)
    sp_p.add_argument("--force-board", action="store_true")

    bf_p = sub.add_parser("build-features", help="Build feature store v4 parquet")
    bf_p.add_argument("--config", "-c", type=str, default="configs/alpha.json")
    bf_p.add_argument("--lookback-days", type=int, default=None)

    alpha_p = sub.add_parser("train-alpha", help="Train LightGBM alpha (forward CV + holdout)")
    alpha_p.add_argument("--config", "-c", type=str, default="configs/alpha.json")
    alpha_p.add_argument("--out-dir", type=str, default=None)
    alpha_p.add_argument("--optuna", action="store_true")
    alpha_p.add_argument("--n-trials", type=int, default=None)

    rank_p = sub.add_parser(
        "train-alpha-rank",
        help="Train ranking alpha (vol-scaled residual ranks)",
    )
    rank_p.add_argument("--config", "-c", type=str, default="configs/alpha.json")
    rank_p.add_argument("--out-dir", type=str, default=None)
    rank_p.add_argument("--run-name", type=str, default=None)
    rank_p.add_argument("--horizon", type=int, default=None)
    rank_p.add_argument("--lookback-days", type=int, default=None)

    wf_p = sub.add_parser(
        "nested-wf-rank",
        help="Nested walk-forward rank → z_sigma quality report",
    )
    wf_p.add_argument("--config", "-c", type=str, default="configs/alpha.json")
    wf_p.add_argument("--out", type=str, default="logs/nested_wf_rank/latest.json")
    wf_p.add_argument("--lookback-days", type=int, default=None)
    wf_p.add_argument("--max-folds", type=int, default=None)
    wf_p.add_argument("--horizons", type=str, default=None)

    bt_p = sub.add_parser(
        "backtest-alpha",
        help="E2E holdout: alpha → portfolio → equity (+ optional sweep)",
    )
    bt_p.add_argument("--model", type=str, default=None)
    bt_p.add_argument("--config", "-c", type=str, default="configs/alpha.json")
    bt_p.add_argument("--portfolio-config", type=str, default="configs/portfolio.json")
    bt_p.add_argument("--holdout-months", type=int, default=None)
    bt_p.add_argument("--out-dir", type=str, default=None)
    bt_p.add_argument("--leverage", type=float, default=None)
    bt_p.add_argument(
        "--margin-mode",
        type=str,
        choices=("gross", "bcs_discount"),
        default=None,
    )
    bt_p.add_argument("--default-discount", type=float, default=None)
    bt_p.add_argument("--margin-budget", type=float, default=None)
    bt_p.add_argument("--sweep", action="store_true")
    bt_p.add_argument("--tune-months", type=int, default=3)
    bt_p.add_argument("--no-short", action="store_true")

    rl_train = sub.add_parser("train-rl", help="Train one single-ticker RL agent")
    rl_train.add_argument("--config", "-c", type=str, default="configs/rl_sber.json")
    rl_train.add_argument("--agent", type=str, default="qrdqn_bal")
    rl_train.add_argument("--out-dir", type=str, default=None)

    rl_sweep = sub.add_parser(
        "train-rl-sweep",
        help="Train RL agents on one ticker or a ticker list (see rl_top10.json)",
    )
    rl_sweep.add_argument("--config", "-c", type=str, default="configs/rl_top30.json")
    rl_sweep.add_argument("--out-dir", type=str, default=None)
    rl_sweep.add_argument("--n-models", type=int, default=None)
    rl_sweep.add_argument(
        "--timesteps-scale",
        type=float,
        default=None,
        help="Scale timesteps (e.g. 0.25 for smoke)",
    )

    rl_bt = sub.add_parser("backtest-rl", help="Holdout backtest for RL policy zip")
    rl_bt.add_argument("--model", type=str, required=True)
    rl_bt.add_argument("--config", "-c", type=str, default="configs/rl_sber.json")
    rl_bt.add_argument("--out-dir", type=str, default=None)

    sub.add_parser("api", help="Run FastAPI server (requires traider[api])")
    sub.add_parser("status", help="Print package status JSON")

    fb = sub.add_parser(
        "frontier-bench",
        help="Bake-off classic / z_sigma / meta / FinRL-X pipelines (synthetic panel)",
    )
    fb.add_argument("--bars", type=int, default=2500)
    fb.add_argument("--seed", type=int, default=7)
    fb.add_argument("--out", type=str, default="logs/frontier_bench")

    cy = sub.add_parser(
        "frontier-cycle",
        help="Cycle all in-repo signals×allocators on MOEX tune/holdout",
    )
    cy.add_argument("--model", type=str, default=None)
    cy.add_argument("--out", type=str, default="logs/frontier_cycle")
    cy.add_argument("--data-dir", type=str, default=None)
    cy.add_argument("--tickers", type=int, default=10)
    cy.add_argument("--max-trials", type=int, default=None)
    cy.add_argument("--lookback-days", type=int, default=900)
    cy.add_argument("--tune-months", type=int, default=3)
    cy.add_argument("--holdout-months", type=int, default=3)

    args = p.parse_args(argv)
    data_dir = os.environ.get("DATA_DIR", "data")
    ckpt = Path(os.environ.get("CHECKPOINT_DIR", "checkpoints"))
    log_root = Path(os.environ.get("LOG_DIR", "logs/traider"))

    if args.cmd == "status":
        print(
            json.dumps(
                {
                    "ok": True,
                    "package": "traider",
                    "mode": "alpha_portfolio_rl",
                    "data_dir": data_dir,
                    "checkpoint_dir": str(ckpt),
                    "rl": True,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.cmd == "frontier-bench":
        from traider.research.frontier_bench import run_frontier_bench

        res = run_frontier_bench(seed=int(args.seed), n_bars=int(args.bars), out_dir=args.out)
        print(json.dumps(res["recommendation"], ensure_ascii=False, indent=2))
        for i, row in enumerate(res["ranking"][:12], 1):
            print(
                f"{i:2d}. {row['name']:28s}  Sharpe={row['sharpe']:7.3f}  "
                f"ret={row['total_return']:7.3f}  mdd={row['max_dd']:7.3f}"
            )
        return

    if args.cmd == "frontier-cycle":
        from traider.research.cycle_all import run_cycle

        model = args.model or str(ckpt / "alpha" / "alpha_rank_v3_vol.joblib")
        res = run_cycle(
            model_path=model,
            data_dir=args.data_dir or data_dir,
            out_dir=args.out,
            n_tickers=int(args.tickers),
            max_trials=args.max_trials,
            lookback_days=args.lookback_days,
            tune_months=args.tune_months,
            holdout_months=args.holdout_months,
        )
        print(json.dumps(res.get("champion"), ensure_ascii=False, indent=2))
        for i, t in enumerate(res.get("top20", [])[:12], 1):
            sharpe = t["tune_sharpe"]
            score = f"{sharpe:6.2f}" if sharpe is not None else "   n/a"
            print(f"{i:2d}. {t['family']:18s} {t['signal']:8s} tune={score} {t['params']}")
        return

    if args.cmd == "api":
        import uvicorn

        uvicorn.run(
            "traider.api.app:app",
            host=os.environ.get("API_HOST", "0.0.0.0"),
            port=int(os.environ.get("API_PORT", "8000")),
            reload=False,
        )
        return


    if args.cmd == "screen-speculate":
        from traider.data.speculate_screen import build_and_save_speculate

        out = build_and_save_speculate(
            data_dir,
            Path(args.out),
            top_n=int(args.top_n),
            min_median_volume=float(args.min_median_volume),
            min_bars=int(args.min_bars),
            interval=str(getattr(args, "interval", "1h") or "1h"),
            min_valtoday=float(getattr(args, "min_valtoday", 5_000_000.0) or 5_000_000.0),
            force_board=bool(getattr(args, "force_board", False)),
            fetch_remote=True,
        )
        print(json.dumps({"ok": True, **out}, ensure_ascii=False, indent=2, default=str))
        return

    if args.cmd == "screen-universe":
        from traider.data.liquid_universe import build_and_save_universe

        out = build_and_save_universe(
            data_dir,
            Path(args.out),
            max_names=int(args.max_names),
            min_median_volume=float(args.min_median_volume),
        )
        print(json.dumps({"ok": True, **out}, ensure_ascii=False, indent=2))
        return

    raw = {}
    cfg_path = getattr(args, "config", None)
    if cfg_path and Path(cfg_path).exists():
        raw = json.loads(Path(cfg_path).read_text(encoding="utf-8"))

    def _tickers() -> list[str]:
        requested = raw.get("tickers") or []
        if requested:
            if not isinstance(requested, list) or any(
                not isinstance(name, str) or not name.strip() for name in requested
            ):
                p.error("tickers must be a list of non-empty instrument symbols")
            return list(dict.fromkeys(name.strip().upper() for name in requested))
        uni_path = Path("configs/universe_liquid.json")
        if uni_path.exists():
            return json.loads(uni_path.read_text(encoding="utf-8"))["tickers"]
        from traider.data.liquid_universe import build_and_save_universe

        screened = build_and_save_universe(
            data_dir,
            uni_path,
            max_names=int(raw.get("max_names") or 40),
            min_median_volume=float(raw.get("min_median_volume") or 30_000),
        )
        return screened["tickers"]

    if args.cmd == "build-features":
        from traider.alpha.panel_v4 import build_or_load_ticker_features
        from traider.features.v4 import FEATURE_VERSION
        from traider.logutil import setup_logging

        setup_logging()
        lookback = int(
            args.lookback_days
            or raw.get("lookback_days")
            or raw.get("moex_lookback_days")
            or 900
        )
        built = []
        for t in _tickers():
            df = build_or_load_ticker_features(t, Path(data_dir), lookback_days=lookback)
            built.append({"ticker": t, "rows": int(len(df))})
        print(
            json.dumps(
                {"ok": True, "feature_version": FEATURE_VERSION, "built": built},
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.cmd == "train-alpha-rank":
        from traider.alpha.train_rank import train_alpha_rank
        from traider.logutil import setup_logging

        setup_logging()
        tickers = _tickers()
        out_dir = args.out_dir or str(ckpt / "alpha")
        result = train_alpha_rank(
            tickers,
            data_dir,
            out_dir,
            lookback_days=int(
                args.lookback_days
                or raw.get("lookback_days")
                or raw.get("moex_lookback_days")
                or 1500
            ),
            horizon=int(args.horizon or raw.get("horizon") or raw.get("max_horizon") or 54),
            holdout_months=int(raw.get("holdout_months", 6)),
            n_splits=int(raw.get("n_splits") or 4),
            run_name=str(args.run_name or raw.get("rank_run_name") or "alpha_rank_v3_vol"),
        )
        print(
            json.dumps(
                {"ok": True, "model_path": result.model_path, **result.metrics},
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.cmd == "nested-wf-rank":
        from traider.alpha.nested_wf_rank import run_nested_wf_rank
        from traider.logutil import setup_logging

        setup_logging()
        tickers = _tickers()
        horizon = int(raw.get("horizon") or raw.get("max_horizon") or 54)
        raw_horizons = args.horizons or raw.get("horizons") or (horizon,)
        if isinstance(raw_horizons, str):
            raw_horizons = raw_horizons.split(",")
        hs = tuple(int(value) for value in raw_horizons if str(value).strip())
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result = run_nested_wf_rank(
            tickers,
            data_dir,
            lookback_days=int(
                args.lookback_days
                or raw.get("lookback_days")
                or raw.get("moex_lookback_days")
                or 1500
            ),
            horizon=horizon,
            horizons=hs or (horizon,),
            max_folds=args.max_folds if args.max_folds is not None else raw.get("max_folds"),
            train_months=int(raw.get("train_months", 12)),
            val_months=int(raw.get("val_months", 2)),
            test_months=int(raw.get("test_months", 1)),
            step_months=int(raw.get("step_months", raw.get("test_months", 1))),
            exclude_holdout_from=raw.get("exclude_holdout_from"),
            holdout_months=int(raw.get("holdout_months", 6)),
            fee_rate=float(raw.get("fee_rate", 0.0003)),
            slippage=float(raw.get("slippage", 0.0001)),
            overnight_borrow_rate=float(raw.get("overnight_borrow_rate", 0.20)),
            overnight_short_rate=float(raw.get("overnight_short_rate", 0.10)),
            vol_scale_labels=bool(raw.get("vol_scale_labels", True)),
            use_meta=bool(raw.get("use_meta", False)),
        )
        out_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        # also mirror latest
        latest = out_path.parent / "latest.json"
        if latest.resolve() != out_path.resolve():
            latest.write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        summary = {k: result[k] for k in result if k != "folds"}
        ok = bool(result["n_valid_folds"])
        print(json.dumps({"ok": ok, "out": str(out_path), **summary}, ensure_ascii=False, indent=2))
        return 0 if ok else 1

    if args.cmd == "train-alpha":
        from traider.logutil import setup_logging

        setup_logging()
        tickers = _tickers()
        out_dir = args.out_dir or str(ckpt / "alpha")
        common = dict(
            lookback_days=int(raw.get("lookback_days") or raw.get("moex_lookback_days") or 900),
            pt_atr=float(raw.get("pt_atr") or 2.0),
            sl_atr=float(raw.get("sl_atr") or 1.0),
            max_horizon=int(raw.get("max_horizon") or 54),
            holdout_months=int(raw.get("holdout_months", 6)),
            n_splits=int(raw.get("n_splits") or 5),
            fee_rt=float(raw.get("fee_rt", 0.0006)),
        )
        use_optuna = bool(args.optuna or raw.get("optuna"))
        if use_optuna:
            from traider.alpha.optuna_lgbm import run_optuna_lgbm

            n_trials = int(args.n_trials or raw.get("optuna_trials") or 40)
            out = run_optuna_lgbm(
                tickers,
                data_dir,
                out_dir,
                n_trials=n_trials,
                run_name=str(raw.get("optuna_run_name") or "alpha_v2_optuna"),
                **common,
            )
            print(json.dumps(out, ensure_ascii=False, indent=2))
        else:
            from traider.alpha.train_v2 import train_alpha_v2

            result = train_alpha_v2(
                tickers,
                data_dir,
                out_dir,
                run_name=str(raw.get("run_name") or "alpha_v2"),
                **common,
            )
            print(
                json.dumps(
                    {
                        "ok": True,
                        "model_path": result.model_path,
                        "backend": result.backend,
                        "cv_auc_mean": result.metrics.get("cv_auc_mean"),
                        "cv_top_decile_net_mean": result.metrics.get(
                            "cv_top_decile_net_mean"
                        ),
                        "holdout": result.metrics.get("holdout"),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        return

    if args.cmd == "backtest-alpha":
        from traider.backtest.alpha_e2e import run_alpha_e2e_holdout
        from traider.logutil import setup_logging

        setup_logging()
        tickers = _tickers()
        port_cfg: dict = {}
        pc = Path(args.portfolio_config)
        if pc.exists():
            port_cfg = json.loads(pc.read_text(encoding="utf-8"))
            port_cfg.pop("note", None)
        model = args.model or str(ckpt / "alpha" / "alpha_v2.joblib")
        out_dir = args.out_dir  # None → timestamped logs/sims/sim_*
        lev = args.leverage
        if lev is None:
            lev = float(port_cfg.get("leverage") or 1.0)
        engine_kwargs = {
            k: port_cfg[k]
            for k in (
                "enter_th",
                "exit_th",
                "topk_long",
                "topk_short",
                "rebalance_every",
                "rebalance_offset",
                "max_w",
                "allow_short",
                "min_edge",
                "rank_mode",
                "min_cs_pct",
                "equal_weight",
                "ignore_regime",
                "weight_eps",
                "sticky",
                "min_score",
                "max_short_score",
                "no_entry_before_hour",
                "no_long_entry_before_hour",
                "market_neutral",
                "no_new_long_below_med",
                "no_new_short_above_breadth",
                "no_new_entry_above_rvol",
                "margin_mode",
                "margin_budget",
                "default_discount",
                "discounts",
                "weight_mode",
                "use_meta_size",
                "meta_enter_th",
                "min_cs_score_std",
                "fee_rate",
                "slippage",
                "max_bar_participation",
                "overnight_borrow_rate",
                "overnight_short_rate",
            )
            if k in port_cfg
        }
        if args.no_short:
            engine_kwargs["allow_short"] = False
            engine_kwargs["topk_short"] = 0
        if args.margin_mode:
            engine_kwargs["margin_mode"] = args.margin_mode
        if args.default_discount is not None:
            engine_kwargs["default_discount"] = float(args.default_discount)
        if args.margin_budget is not None:
            engine_kwargs["margin_budget"] = float(args.margin_budget)
        metrics = run_alpha_e2e_holdout(
            model,
            data_dir,
            tickers,
            lookback_days=int(
                raw.get("lookback_days") or raw.get("moex_lookback_days") or 900
            ),
            holdout_months=int(
                args.holdout_months
                if args.holdout_months is not None
                else raw.get("holdout_months", 6)
            ),
            out_dir=out_dir,
            allow_short=bool(engine_kwargs.get("allow_short", True)),
            leverage=float(lev),
            engine_kwargs={**engine_kwargs, "leverage": float(lev)},
            sweep=bool(args.sweep),
            tune_months=args.tune_months,
        )
        print(json.dumps({"ok": True, **metrics}, ensure_ascii=False, indent=2))
        return

    if args.cmd == "train-rl":
        from traider.logutil import setup_logging
        from traider.rl.algorithms import default_agent_roster
        from traider.rl.train import train_agent

        setup_logging()
        rl_cfg = raw if raw else json.loads(
            Path("configs/rl_sber.json").read_text(encoding="utf-8")
        )
        roster = {s.name: s for s in default_agent_roster(12)}
        spec = roster.get(args.agent)
        if spec is None:
            p.error(f"unknown RL agent {args.agent!r} (available: {', '.join(roster)})")
        out = train_agent(
            spec,
            ticker=str(rl_cfg.get("ticker") or "SBER"),
            data_dir=data_dir,
            out_dir=args.out_dir or str(ckpt / "rl"),
            lookback_days=int(rl_cfg.get("lookback_days") or 900),
            interval_minutes=int(rl_cfg.get("interval_minutes") or 60),
            holdout_months=int(rl_cfg.get("holdout_months", 6)),
            val_months=int(rl_cfg.get("val_months", 3)),
            n_envs=int(rl_cfg.get("n_envs", 2)),
            use_alpha=bool(rl_cfg.get("use_alpha", True)),
            select_checkpoint=bool(rl_cfg.get("select_checkpoint", True)),
            execution=rl_cfg.get("execution"),
        )
        print(json.dumps({"ok": True, **out}, ensure_ascii=False, indent=2))
        return

    if args.cmd == "train-rl-sweep":
        from traider.logutil import setup_logging
        from traider.rl.sweep import run_sweep

        setup_logging()
        rl_cfg = dict(raw) if raw else json.loads(
            Path("configs/rl_sber.json").read_text(encoding="utf-8")
        )
        rl_cfg["data_dir"] = data_dir
        rl_cfg["out_dir"] = args.out_dir or rl_cfg.get("out_dir") or str(ckpt / "rl")
        if args.n_models is not None:
            rl_cfg["n_models"] = int(args.n_models)
        if args.timesteps_scale is not None:
            rl_cfg["timesteps_scale"] = float(args.timesteps_scale)
        out = run_sweep(rl_cfg)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if out["ok"] else 1

    if args.cmd == "backtest-rl":
        from traider.logutil import setup_logging
        from traider.rl.backtest import backtest_policy

        setup_logging()
        rl_cfg = raw if raw else {}
        out = backtest_policy(
            policy_path=args.model,
            data_dir=data_dir,
            out_dir=args.out_dir,
            ticker=rl_cfg.get("ticker"),
            lookback_days=rl_cfg.get("lookback_days"),
            interval_minutes=rl_cfg.get("interval_minutes"),
            holdout_months=rl_cfg.get("holdout_months"),
            val_months=rl_cfg.get("val_months"),
            execution=rl_cfg.get("execution"),
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return


if __name__ == "__main__":
    raise SystemExit(main())
