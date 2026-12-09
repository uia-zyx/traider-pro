"""Job manager for alpha / features / backtest CLI subprocesses."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

JobType = Literal[
    "train_alpha",
    "train_alpha_rank",
    "nested_wf_rank",
    "backtest_alpha",
    "build_features",
    "screen_universe",
    "screen_speculate",
    "train_rl",
    "train_rl_sweep",
    "backtest_rl",
    "train_note_torch",
]
JobStatus = Literal["queued", "running", "completed", "failed", "stopped"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Job:
    id: str
    type: JobType
    status: JobStatus
    created_at: str
    config: dict[str, Any] = field(default_factory=dict)
    started_at: str | None = None
    finished_at: str | None = None
    pid: int | None = None
    exit_code: int | None = None
    error: str | None = None
    log_path: str | None = None
    result_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class JobManager:
    """Runs at most one heavy CLI job via subprocess."""

    def __init__(self, jobs_dir: Path):
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._proc: subprocess.Popen[str] | None = None
        self._active_id: str | None = None
        self._load_existing()

    def _load_existing(self) -> None:
        for path in sorted(self.jobs_dir.glob("*/job.json"), reverse=True):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                job = Job(**{k: raw[k] for k in Job.__dataclass_fields__ if k in raw})
                if job.status == "running":
                    job.status = "failed"
                    job.error = "interrupted (api restart)"
                    job.finished_at = _utc_now()
                    self._persist(job)
                self._jobs[job.id] = job
            except Exception:
                continue

    def list_jobs(self, limit: int = 50) -> list[Job]:
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return items[:limit]

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def active_job(self) -> Job | None:
        with self._lock:
            if not self._active_id:
                return None
            return self._jobs.get(self._active_id)

    def create(self, job_type: JobType, config: dict[str, Any]) -> Job:
        with self._lock:
            active = self._jobs.get(self._active_id) if self._active_id else None
            if active is not None and active.status == "running":
                raise RuntimeError("busy")
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("busy")

            job_id = uuid.uuid4().hex[:12]
            job_dir = self.jobs_dir / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            log_path = job_dir / "job.log"
            result_path = job_dir / "result.json"
            cfg_path = job_dir / "config.json"
            cfg = dict(config or {})
            cfg_path.write_text(
                json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

            job = Job(
                id=job_id,
                type=job_type,
                status="queued",
                created_at=_utc_now(),
                config=cfg,
                log_path=str(log_path),
                result_path=str(result_path),
            )
            self._jobs[job_id] = job
            self._persist(job)
            self._active_id = job_id

        threading.Thread(
            target=self._run, args=(job_id,), name=f"job-{job_id}", daemon=True
        ).start()
        return job

    def _build_cmd(self, job: Job, job_dir: Path) -> list[str]:
        cfg_path = job_dir / "config.json"
        data_dir = os.environ.get("DATA_DIR", "data")
        ckpt = Path(os.environ.get("CHECKPOINT_DIR", "checkpoints"))
        log_dir = Path(os.environ.get("LOG_DIR", "logs/traider")).parent
        cfg = job.config

        if job.type == "screen_speculate":
            cmd = [
                "traider",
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
                "traider",
                "screen-universe",
                "--out",
                str(Path("configs/universe_liquid.json")),
                "--max-names",
                str(int(cfg.get("max_names") or 40)),
                "--min-median-volume",
                str(float(cfg.get("min_median_volume") or 30_000)),
            ]
        if job.type == "build_features":
            return ["traider", "build-features", "-c", str(cfg_path)]
        if job.type == "train_alpha":
            cmd = [
                "traider",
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
                "traider",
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
                "traider",
                "nested-wf-rank",
                "-c",
                str(cfg_path),
                "--out",
                str(log_dir / "nested_wf_rank" / "latest.json"),
            ]
            return cmd
        if job.type == "backtest_alpha":
            model = cfg.get("model") or str(ckpt / "alpha" / "alpha_v2.joblib")
            # Leave out_dir empty → e2e creates timestamped logs/sims/sim_*
            cmd = [
                "traider",
                "backtest-alpha",
                "-c",
                str(cfg_path),
                "--model",
                str(model),
                "--portfolio-config",
                str(cfg.get("portfolio_config") or "configs/portfolio.json"),
                "--holdout-months",
                str(int(cfg.get("holdout_months") or 6)),
            ]
            if cfg.get("out_dir"):
                cmd += ["--out-dir", str(cfg["out_dir"])]
            if cfg.get("sweep"):
                cmd.append("--sweep")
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
                "traider",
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
                "traider",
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
                "traider",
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
            # Best study: experiments/study_note_torch_5 (BC→RPPO, +42% holdout)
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
            if not merged.get("tickers"):
                merged["tickers"] = ["MTLR", "AFKS", "MAGN", "RUAL", "AFLT"]
            # Variable N from job; slots auto-clamped in run.py
            tickers = merged.get("tickers") or ["MTLR", "AFKS", "MAGN", "RUAL", "AFLT"]
            merged["tickers"] = [str(t).upper() for t in tickers]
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
            merged.setdefault("out_dir", str(ckpt / "note_torch"))
            merged.setdefault("data_dir", str(Path(os.environ.get("DATA_DIR", "data"))))
            cfg_path.write_text(
                json.dumps(merged, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            return ["python", "-u", str(run_py), "--config", str(cfg_path)]
        raise ValueError(f"unknown job type: {job.type}")

    def _run(self, job_id: str) -> None:
        job = self.get(job_id)
        if job is None:
            return
        job_dir = self.jobs_dir / job_id
        log_path = Path(job.log_path or (job_dir / "job.log"))
        result_path = Path(job.result_path or (job_dir / "result.json"))

        try:
            cmd = self._build_cmd(job, job_dir)
        except Exception as e:
            job.status = "failed"
            job.error = str(e)
            job.finished_at = _utc_now()
            self._persist(job)
            return

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        job.status = "running"
        job.started_at = _utc_now()
        self._persist(job)

        with log_path.open("w", encoding="utf-8") as logf:
            logf.write(f"$ {' '.join(cmd)}\n\n")
            logf.flush()
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=logf,
                    stderr=subprocess.STDOUT,
                    text=True,
                    cwd=str(Path.cwd()),
                    env=env,
                )
            except Exception as e:
                job.status = "failed"
                job.error = str(e)
                job.finished_at = _utc_now()
                self._persist(job)
                return

            with self._lock:
                self._proc = proc
                job.pid = proc.pid
            self._persist(job)
            code = proc.wait()
            with self._lock:
                self._proc = None
                if self._active_id == job_id:
                    self._active_id = None

        job.exit_code = int(code)
        job.finished_at = _utc_now()
        if code == 0:
            job.status = "completed"
            # try capture last JSON object from log as result
            try:
                text = log_path.read_text(encoding="utf-8", errors="replace")
                # last {...} block
                start = text.rfind("\n{")
                if start >= 0:
                    blob = text[start + 1 :].strip()
                    # trim after matching braces roughly
                    result_path.write_text(blob.split("\n\n")[0] + "\n", encoding="utf-8")
            except Exception:
                pass
            # After RL: squeeze juice (best.json + trade recipe)
            if job.type in ("train_rl", "train_rl_sweep"):
                try:
                    from traider.live.rl_squeeze import squeeze_summary

                    juice = squeeze_summary()
                    juice_path = job_dir / "rl_squeeze.json"
                    juice_path.write_text(
                        json.dumps(juice, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    with log_path.open("a", encoding="utf-8") as logf:
                        b = juice.get("best") if isinstance(juice.get("best"), dict) else {}
                        logf.write(
                            f"\n# rl_squeeze ok={juice.get('ok')} best={b.get('run_id') or b.get('agent')}\n"
                        )
                except Exception as exc:  # noqa: BLE001 — never fail the job on juice
                    with log_path.open("a", encoding="utf-8") as logf:
                        logf.write(f"\n# rl_squeeze failed: {exc}\n")
            if job.type == "train_note_torch":
                # Prefer study artifact result over log scrape
                try:
                    ckpt_root = Path(os.environ.get("CHECKPOINT_DIR", "checkpoints"))
                    art_dir = ckpt_root / "note_torch"
                    art = art_dir / "result.json"
                    if not art.is_file():
                        art = ckpt_root / "note_torch_5" / "result.json"
                        art_dir = art.parent
                    if art.is_file():
                        result_path.write_text(art.read_text(encoding="utf-8"), encoding="utf-8")
                        with log_path.open("a", encoding="utf-8") as logf:
                            logf.write(f"\n# note_torch result copied from {art}\n")
                    # Auto-register + champion/challenger promote
                    try:
                        from traider.ops.note_registry import promote_note_run

                        # Snapshot this job's challenger under registry/runs via promote
                        # Challenger = art_dir just written; champion = same art_dir best.pt
                        decision = promote_note_run(
                            challenger_dir=art_dir,
                            champion_dir=art_dir,
                            registry_dir=art_dir / "registry",
                        )
                        dec_path = job_dir / "promote_decision.json"
                        dec_path.write_text(
                            json.dumps(decision, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8",
                        )
                        with log_path.open("a", encoding="utf-8") as logf:
                            logf.write(
                                f"\n# note promote={decision.get('promote')} "
                                f"reason={decision.get('reason')} "
                                f"sharpe={((decision.get('challenger') or {}).get('sharpe'))}\n"
                            )
                    except Exception as promo_exc:  # noqa: BLE001
                        with log_path.open("a", encoding="utf-8") as logf:
                            logf.write(f"\n# note promote failed: {promo_exc}\n")
                    # Push to S3/MinIO when ARTIFACT_S3_ENDPOINT is set
                    try:
                        from traider.storage.artifacts import publish_note_torch

                        pub = publish_note_torch(art_dir, run_id=job_id)
                        pub_path = job_dir / "artifacts_publish.json"
                        pub_path.write_text(
                            json.dumps(pub, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8",
                        )
                        with log_path.open("a", encoding="utf-8") as logf:
                            logf.write(
                                f"\n# artifacts publish ok={pub.get('ok')} "
                                f"enabled={pub.get('enabled')} n={len(pub.get('uris') or {})}\n"
                            )
                    except Exception as pub_exc:  # noqa: BLE001
                        with log_path.open("a", encoding="utf-8") as logf:
                            logf.write(f"\n# artifacts publish failed: {pub_exc}\n")
                except Exception as exc:  # noqa: BLE001
                    with log_path.open("a", encoding="utf-8") as logf:
                        logf.write(f"\n# note_torch result copy failed: {exc}\n")
        else:
            job.status = "failed"
            job.error = f"exit_code={code}"
        self._persist(job)

    def stop(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            proc = self._proc if self._active_id == job_id else None
            if proc is not None and proc.poll() is None:
                try:
                    if os.name == "nt":
                        proc.terminate()
                    else:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    proc.kill()
            job.status = "stopped"
            job.finished_at = _utc_now()
            job.error = job.error or "stopped by user"
            if self._active_id == job_id:
                self._active_id = None
            self._persist(job)
            return job

    def _persist(self, job: Job) -> None:
        path = self.jobs_dir / job.id / "job.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(job.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        time.sleep(0)  # yield
