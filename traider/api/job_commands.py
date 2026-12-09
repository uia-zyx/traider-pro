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


from traider.data.runtime_state import LIQUID_UNIVERSE, SPECULATE_UNIVERSE, state_path
from traider.sdk.application import ARCHIVED_ALGORITHM_IDS, LEGACY_JOB_IDS, sdk_job_allowed

NOTE_EXPERIMENT = Path("experiments/study_note_torch_5")


def _managed_path(raw: str, root: Path, field: str) -> Path:
    """Resolve either a managed path from cwd or a relative artifact ID."""
    anchor = root.absolute()
    root = anchor.resolve()
    value = Path(raw)
    if ".." in value.parts:
        raise ValueError(f"{field} должен находиться в {root.name}")
    as_path = value.absolute()
    path = (as_path if value.is_absolute() or as_path.is_relative_to(anchor) else root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"{field} должен находиться в {root.name}")
    return path


def build_job_command(job: Job, job_dir: Path) -> list[str]:
    cfg_path = job_dir / "config.json"
    ckpt = Path(os.environ.get("CHECKPOINT_DIR", "checkpoints"))
    cfg = job.config
    cli = [sys.executable, "-m", "traider.cli"]
    logs = Path(os.environ.get("LOG_DIR", "logs/traider")).parent

    if job.type in ("train_alpha", "train_alpha_rank"):
        for field in ("run_name", "rank_run_name", "optuna_run_name"):
            if field in cfg and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", str(cfg[field])):
                raise ValueError(f"Недопустимое имя запуска ({field})")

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

    if job.type in LEGACY_JOB_IDS or job.type == "train_sdk":
        algorithm_id = job.type
        params = dict(cfg)
        if job.type == "train_sdk":
            algorithm_id = cfg.get("algorithm_id")
            params = cfg.get("parameters", {})
            if not isinstance(algorithm_id, str) or algorithm_id in ARCHIVED_ALGORITHM_IDS or not isinstance(params, dict):
                raise ValueError("Укажите ID установленного алгоритма и объект параметров")
            if not sdk_job_allowed(algorithm_id):
                raise ValueError(f"Алгоритм SDK не подключён: {algorithm_id}")
        elif job.type == "nested_wf_rank":
            params["out"] = str(job_dir / "latest.json")
        elif job.type == "train_alpha_rank":
            params["out_dir"] = str(ckpt / "alpha")
        elif job.type == "train_rl_sweep":
            if cfg.get("out_dir"):
                params["out_dir"] = str(_managed_path(str(cfg["out_dir"]), ckpt, "out_dir"))
        elif job.type == "train_note_torch":
            configured = params.pop("experiment_dir", None)
            if configured and Path(configured).resolve() != NOTE_EXPERIMENT.resolve():
                raise ValueError("NoteTorch запускается из каталога проекта")

        cfg_path.write_text(json.dumps(params, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return [
            sys.executable, "-m", "traider.sdk", "run", algorithm_id,
            "--config", str(cfg_path),
            "--data-dir", os.environ.get("DATA_DIR", "data"),
            "--checkpoint-dir", str(ckpt), "--artifact-dir", str(job_dir),
        ]

    if job.type == "screen_speculate":
        cmd = [
            *cli,
            "screen-speculate",
            "--out",
            str(state_path(SPECULATE_UNIVERSE)),
            "--preview-only",
            "--top-n",
            str(int(cfg.get("top_n") or 15)),
            "--min-median-volume",
            str(float(cfg.get("min_median_volume") or 0)),
            "--min-bars",
            str(int(cfg.get("min_bars") or 80)),
            "--interval",
            str(cfg.get("interval") or "1h"),
            "--min-valtoday",
            str(float(cfg.get("min_valtoday", 5_000_000))),
        ]
        if cfg.get("force_board"):
            cmd.append("--force-board")
        return cmd
    if job.type == "screen_universe":
        return [
            *cli,
            "screen-universe",
            "--out",
            str(state_path(LIQUID_UNIVERSE)),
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
        model = _managed_path(str(cfg["model"]), ckpt, "model") if cfg.get("model") else ckpt / "alpha" / "alpha_v2.joblib"
        portfolio = _managed_path(str(cfg["portfolio_config"]), Path("configs"), "portfolio_config") if cfg.get("portfolio_config") else Path("configs/portfolio.json")
        # Leave out_dir empty → e2e creates timestamped logs/sims/sim_*
        cmd = [
            *cli,
            "backtest-alpha",
            "-c",
            str(cfg_path),
            "--model",
            str(model),
            "--portfolio-config",
            str(portfolio),
            "--holdout-months",
            str(int(cfg.get("holdout_months", 6))),
        ]
        if cfg.get("out_dir"):
            cmd += ["--out-dir", str(_managed_path(str(cfg["out_dir"]), logs, "out_dir"))]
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
    if job.type == "backtest_rl":
        model = _managed_path(str(cfg["model"]), ckpt, "model") if cfg.get("model") else ckpt / "rl" / "best.json"
        # best.json points to policy; allow direct zip path
        if model.suffix == ".json":
            policy = json.loads(model.read_text(encoding="utf-8")).get("policy")
            if not isinstance(policy, str) or not policy:
                raise ValueError("Указатель RL не содержит обученной политики")
            model = _managed_path(policy, ckpt, "policy")
        cmd = [
            *cli,
            "backtest-rl",
            "-c",
            str(cfg_path),
            "--model",
            str(model),
        ]
        if cfg.get("out_dir"):
            cmd += ["--out-dir", str(_managed_path(str(cfg["out_dir"]), logs, "out_dir"))]
        return cmd
    raise ValueError(f"unknown job type: {job.type}")
