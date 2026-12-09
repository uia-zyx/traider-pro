"""Translate API job requests into the project’s offline CLI commands."""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

if TYPE_CHECKING:
    from traider.api.jobs import Job


def build_job_command(job: Job, job_dir: Path) -> list[str]:
    cfg_path = job_dir / "config.json"
    ckpt = Path(os.environ.get("CHECKPOINT_DIR", "checkpoints"))
    cfg = job.config
    cli = [sys.executable, "-m", "traider.cli"]

    if "tickers" in cfg:
        raw = cfg["tickers"]
        if not isinstance(raw, list) or any(
            not isinstance(item, str) or not re.fullmatch(r"[A-Z0-9][A-Z0-9_.-]{0,31}", item.strip().upper())
            for item in raw
        ):
            raise ValueError("Укажите корректные тикеры MOEX")
        tickers = list(dict.fromkeys(item.strip().upper() for item in raw))
        minimum = 1 if job.type in ("train_rl", "train_rl_sweep", "backtest_rl", "build_features") else 2
        if len(tickers) < minimum:
            raise ValueError(f"Выберите не менее {minimum} тикеров")
        cfg = {**cfg, "tickers": tickers}
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if job.type == "screen_speculate":
        cmd = [
            *cli,
            "screen-speculate",
            "--out",
            str(Path("configs/universe_speculate.json")),
            "--top-n",
            str(int(cfg.get("top_n") or 15)),
            "--min-median-volume",
            str(float(cfg.get("min_median_volume") or 0)),
            "--min-bars",
            str(int(cfg.get("min_bars") or 80)),
            "--interval",
            str(cfg.get("interval") or "1h"),
            "--min-valtoday",
            str(float(cfg.get("min_valtoday") or 5_000_000)),
        ]
        if cfg.get("force_board"):
            cmd.append("--force-board")
        return cmd
    if job.type == "screen_universe":
        return [
            *cli,
            "screen-universe",
            "--out",
            str(Path("configs/universe_liquid.json")),
            "--max-names",
            str(int(cfg.get("max_names") or 40)),
            "--min-median-volume",
            str(float(cfg.get("min_median_volume") or 30_000)),
        ]
    if job.type == "build_features":
        return [*cli, "build-features", "-c", str(cfg_path)]
    if job.type == "train_alpha":
        cmd = [
            *cli,
            "train-alpha",
            "-c",
            str(cfg_path),
            "--out-dir",
            str(ckpt / "alpha"),
        ]
        if cfg.get("optuna"):
            cmd += ["--optuna", "--n-trials", str(int(cfg.get("optuna_trials") or 40))]
        return cmd
    if job.type == "train_alpha_rank":
        cmd = [
            *cli,
            "train-alpha-rank",
            "-c",
            str(cfg_path),
            "--out-dir",
            str(ckpt / "alpha"),
        ]
        if cfg.get("run_name"):
            cmd += ["--run-name", str(cfg["run_name"])]
        return cmd
    if job.type == "nested_wf_rank":
        cmd = [
            *cli,
            "nested-wf-rank",
            "-c",
            str(cfg_path),
            "--out",
            str(job_dir / "latest.json"),
        ]
        return cmd
    if job.type == "policy_benchmark":
        tickers = cfg.get("tickers")
        if (
            not isinstance(tickers, list) or len(tickers) < 2
            or any(not isinstance(t, str) or not t.isascii() or not t.isalnum() or len(t) > 24 for t in tickers)
            or len({t.upper() for t in tickers}) < 2
        ):
            raise ValueError("Укажите не менее двух тикеров MOEX")
        first_test = date.fromisoformat(str(cfg.get("first_test") or "2025-01-01"))
        as_of = date.fromisoformat(str(cfg.get("as_of") or ""))
        if as_of < first_test or as_of >= datetime.now(ZoneInfo("Europe/Moscow")).date():
            raise ValueError("Укажите завершённый период тестирования")
        return [
            sys.executable, "-m", "traider.research.policy_benchmark",
            "--data-dir", os.environ.get("DATA_DIR", "data"),
            "--first-test", first_test.isoformat(), "--as-of", as_of.isoformat(),
            "--out", str(job_dir / "benchmark.json"), "--tickers", *tickers,
        ]
    if job.type == "backtest_alpha":
        model = cfg.get("model") or str(ckpt / "alpha" / "alpha_v2.joblib")
        # Leave out_dir empty → e2e creates timestamped logs/sims/sim_*
        cmd = [
            *cli,
            "backtest-alpha",
            "-c",
            str(cfg_path),
            "--model",
            str(model),
            "--portfolio-config",
            str(cfg.get("portfolio_config") or "configs/portfolio.json"),
            "--holdout-months",
            str(int(cfg.get("holdout_months", 6))),
        ]
        if cfg.get("out_dir"):
            cmd += ["--out-dir", str(cfg["out_dir"])]
        if cfg.get("sweep"):
            cmd += ["--sweep", "--tune-months", str(int(cfg.get("tune_months", 3)))]
        if cfg.get("leverage") is not None:
            cmd += ["--leverage", str(float(cfg["leverage"]))]
        if cfg.get("margin_mode") in ("gross", "bcs_discount"):
            cmd += ["--margin-mode", str(cfg["margin_mode"])]
        if cfg.get("default_discount") is not None:
            cmd += ["--default-discount", str(float(cfg["default_discount"]))]
        if cfg.get("margin_budget") is not None:
            cmd += ["--margin-budget", str(float(cfg["margin_budget"]))]
        if cfg.get("no_short"):
            cmd.append("--no-short")
        return cmd
    if job.type == "train_rl":
        cmd = [
            *cli,
            "train-rl",
            "-c",
            str(cfg_path),
            "--out-dir",
            str(ckpt / "rl"),
        ]
        if cfg.get("agent"):
            cmd += ["--agent", str(cfg["agent"])]
        return cmd
    if job.type == "train_rl_sweep":
        cmd = [
            *cli,
            "train-rl-sweep",
            "-c",
            str(cfg_path),
            "--out-dir",
            str(cfg.get("out_dir") or (ckpt / "rl")),
        ]
        if cfg.get("n_models") is not None:
            cmd += ["--n-models", str(int(cfg["n_models"]))]
        if cfg.get("timesteps_scale") is not None:
            cmd += ["--timesteps-scale", str(float(cfg["timesteps_scale"]))]
        return cmd
    if job.type == "backtest_rl":
        model = cfg.get("model") or str(ckpt / "rl" / "best.json")
        # best.json points to policy; allow direct zip path
        model_path = Path(str(model))
        if model_path.suffix == ".json" and model_path.exists():
            try:
                model = json.loads(model_path.read_text(encoding="utf-8")).get(
                    "policy", model
                )
            except Exception:
                pass
        cmd = [
            *cli,
            "backtest-rl",
            "-c",
            str(cfg_path),
            "--model",
            str(model),
        ]
        if cfg.get("out_dir"):
            cmd += ["--out-dir", str(cfg["out_dir"])]
        return cmd
    if job.type == "train_note_torch":
        exp = Path(cfg.get("experiment_dir") or "experiments/study_note_torch_5")
        run_py = exp / "run.py"
        if not run_py.is_file():
            raise FileNotFoundError(f"note torch runner missing: {run_py}")
        # Merge study defaults with job overrides into cfg_path
        base = {}
        base_cfg = exp / "config.json"
        if base_cfg.is_file():
            try:
                base = json.loads(base_cfg.read_text(encoding="utf-8"))
            except Exception:
                base = {}
        merged = {**base, **cfg}
        tickers = merged.get("tickers")
        if not isinstance(tickers, list) or len(tickers) < 2:
            raise ValueError("NoteTorch requires at least two selected tickers")
        if cfg.get("smoke"):
            # Fast path for CI / UI smoke
            merged.setdefault("stage1", {})
            merged.setdefault("stage2", {})
            if isinstance(merged["stage1"], dict):
                merged["stage1"] = {
                    **merged["stage1"],
                    "total_updates": int(cfg.get("smoke_updates") or 4),
                }
            if isinstance(merged["stage2"], dict):
                merged["stage2"] = {
                    **merged["stage2"],
                    "total_updates": int(cfg.get("smoke_updates2") or 3),
                }
            merged["bc_epochs"] = int(cfg.get("smoke_bc_epochs") or 2)
            merged["bc_batches"] = int(cfg.get("smoke_bc_batches") or 20)
            merged["num_envs"] = int(cfg.get("smoke_envs") or 8)
        merged["out_dir"] = str(job_dir / "note_torch")
        merged.setdefault("data_dir", str(Path(os.environ.get("DATA_DIR", "data"))))
        cfg_path.write_text(
            json.dumps(merged, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return [sys.executable, "-u", str(run_py), "--config", str(cfg_path)]
    raise ValueError(f"unknown job type: {job.type}")
