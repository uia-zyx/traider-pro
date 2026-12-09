"""Adapters for the training implementations shipped with Traider."""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from traider.sdk.core import TrainingAlgorithm, TrainingContext

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class _BuiltinAlgorithm:
    id: str
    title: str
    runner: Callable[[TrainingContext], Mapping[str, Any]]

    def run(self, context: TrainingContext) -> Mapping[str, Any]:
        return self.runner(context)


def _symbols(requested: Any) -> list[str]:
    if not isinstance(requested, list) or any(
        not isinstance(symbol, str)
        or not re.fullmatch(r"[A-Z0-9][A-Z0-9_.-]{0,31}", symbol.strip().upper())
        for symbol in requested
    ):
        raise ValueError("tickers must be a list of MOEX instrument symbols")
    return list(dict.fromkeys(symbol.strip().upper() for symbol in requested))


def _rank_tickers(context: TrainingContext) -> list[str]:
    cfg = context.config
    if "tickers" in cfg:
        tickers = _symbols(cfg["tickers"])
    else:
        from traider.data.runtime_state import LIQUID_UNIVERSE, resolve_state_path

        path = resolve_state_path(LIQUID_UNIVERSE, data_dir=context.data_dir)
        if path.is_file():
            universe = json.loads(path.read_text(encoding="utf-8"))
        else:
            from traider.data.liquid_universe import build_and_save_universe

            universe = build_and_save_universe(
                context.data_dir,
                context.artifact_dir / "universe_liquid.json",
                max_names=int(cfg.get("max_names") or 40),
                min_median_volume=float(cfg.get("min_median_volume") or 30_000),
            )
        tickers = _symbols(universe["tickers"])
    if len(tickers) < 2:
        raise ValueError("ranking requires at least two unique tickers")
    return tickers


def _train_alpha_rank(context: TrainingContext) -> dict[str, Any]:
    from traider.alpha.train_rank import train_alpha_rank

    cfg = context.config
    run_name = str(cfg.get("run_name") or cfg.get("rank_run_name") or "alpha_rank_v3_vol")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", run_name):
        raise ValueError("run_name must be a filename stem")
    result = train_alpha_rank(
        _rank_tickers(context),
        context.data_dir,
        Path(cfg.get("out_dir") or context.checkpoint_dir / "alpha"),
        lookback_days=int(cfg.get("lookback_days") or cfg.get("moex_lookback_days") or 1500),
        horizon=int(cfg.get("horizon") or cfg.get("max_horizon") or 54),
        holdout_months=int(cfg.get("holdout_months", 6)),
        n_splits=int(cfg.get("n_splits") or 4),
        run_name=run_name,
    )
    report = {"ok": True, "model_path": result.model_path, **result.metrics}
    if cfg.get("walk_forward") is True:
        from traider.sdk import TrainingContext

        validation = _nested_wf_rank(TrainingContext(
            config={**cfg, "out": str(context.artifact_dir / "latest.json")},
            data_dir=context.data_dir, checkpoint_dir=context.checkpoint_dir,
            artifact_dir=context.artifact_dir,
        ))
        report["walk_forward"] = validation
        if not validation["ok"]:
            report.update(ok=False, error="Недостаточно данных для walk-forward")
    return report


def _nested_wf_rank(context: TrainingContext) -> dict[str, Any]:
    from traider.alpha.nested_wf_rank import run_nested_wf_rank

    cfg = context.config
    horizon = int(cfg.get("horizon") or cfg.get("max_horizon") or 54)
    horizons = cfg.get("horizons") or (horizon,)
    if isinstance(horizons, str):
        horizons = horizons.split(",")
    hs = tuple(int(value) for value in horizons if str(value).strip())
    test_months = int(cfg.get("test_months", 1))
    max_folds = cfg.get("max_folds")
    result = run_nested_wf_rank(
        _rank_tickers(context),
        context.data_dir,
        lookback_days=int(cfg.get("lookback_days") or cfg.get("moex_lookback_days") or 1500),
        horizon=horizon,
        horizons=hs or (horizon,),
        train_months=int(cfg.get("train_months", 12)),
        val_months=int(cfg.get("val_months", 2)),
        test_months=test_months,
        step_months=int(cfg.get("step_months", test_months)),
        max_folds=int(max_folds) if max_folds is not None else None,
        exclude_holdout_from=cfg.get("exclude_holdout_from"),
        holdout_months=int(cfg.get("holdout_months", 6)),
        use_meta=bool(cfg.get("use_meta", False)),
        weight_eps=float(cfg.get("weight_eps", 0.12)),
        fee_rate=float(cfg.get("fee_rate", 0.0003)),
        slippage=float(cfg.get("slippage", 0.0001)),
        overnight_borrow_rate=float(cfg.get("overnight_borrow_rate", 0.20)),
        overnight_short_rate=float(cfg.get("overnight_short_rate", 0.10)),
        min_cs_score_std=float(cfg.get("min_cs_score_std", 0.0)),
        max_w=float(cfg.get("max_w", 0.20)),
        vol_scale_labels=bool(cfg.get("vol_scale_labels", True)),
    )
    out = Path(cfg.get("out") or context.artifact_dir / "latest.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    report = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    out.write_text(report, encoding="utf-8")
    latest = out.parent / "latest.json"
    if latest.resolve() != out.resolve():
        latest.write_text(report, encoding="utf-8")
    return {**result, "ok": bool(result["n_valid_folds"]), "out": str(out)}


def _train_rl_sweep(context: TrainingContext) -> dict[str, Any]:
    from traider.rl.sweep import run_sweep

    cfg = dict(context.config) or {"ticker": "SBER"}
    if "tickers" in cfg:
        cfg["tickers"] = _symbols(cfg["tickers"])
        if not cfg["tickers"]:
            raise ValueError("RL sweep requires at least one selected ticker")
    cfg["data_dir"] = str(context.data_dir)
    cfg["out_dir"] = str(cfg.get("out_dir") or context.checkpoint_dir / "rl")
    return run_sweep(cfg)


def _note_settings(
    context: TrainingContext, defaults: Mapping[str, Any],
) -> dict[str, Any]:
    overrides = dict(context.config)
    # The legacy hint identified the bundled trainer, now resolved by the package.
    overrides.pop("experiment_dir", None)
    cfg = {**defaults, **overrides}
    cfg["tickers"] = _symbols(cfg["tickers"])
    if len(cfg["tickers"]) < 2:
        raise ValueError("NoteTorch requires at least two unique tickers")
    for key in ("stage1", "stage2"):
        stage = cfg[key]
        if not isinstance(stage, Mapping):
            raise ValueError(f"{key} must be an object")
        cfg[key] = {**defaults[key], **stage}
    if cfg.get("smoke"):
        cfg["stage1"]["total_updates"] = int(cfg.get("smoke_updates") or 4)
        cfg["stage2"]["total_updates"] = int(cfg.get("smoke_updates2") or 3)
        cfg["bc_epochs"] = int(cfg.get("smoke_bc_epochs") or 2)
        cfg["bc_batches"] = int(cfg.get("smoke_bc_batches") or 20)
        cfg["num_envs"] = int(cfg.get("smoke_envs") or 8)
    return cfg


def _train_note_torch(context: TrainingContext) -> dict[str, Any]:
    from traider.models.note.cli import load_config, run_training

    cfg = _note_settings(context, load_config())
    root = context.artifact_dir / "note_torch"
    root.mkdir(parents=True, exist_ok=True)
    cfg["out_dir"] = str(root)
    cfg["data_dir"] = str(context.data_dir)
    config_path = root / "runtime-config.json"
    config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, **run_training(cfg)}


CROSS_SECTIONAL_ID = "train_cross_sectional"
PORTFOLIO_RL_ID = "train_portfolio_rl"
NOTE_TORCH_ID = "train_note_torch"


def _portfolio_config(context: TrainingContext) -> tuple[list[str], int, str | None]:
    cfg = context.config
    end = cfg.get("end")
    if end is not None and (not isinstance(end, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", end)):
        raise ValueError("Укажите конец истории в формате YYYY-MM-DD")
    return _symbols(cfg.get("tickers")), cfg.get("epochs", 24), end


def _train_cross_sectional(context: TrainingContext) -> dict[str, Any]:
    from traider.models.cross_sectional.training import train_cross_sectional

    tickers, epochs, end = _portfolio_config(context)
    return train_cross_sectional(tickers, context.data_dir, context.artifact_dir, epochs=epochs, end=end)


def _train_portfolio_rl(context: TrainingContext) -> dict[str, Any]:
    from traider.models.cross_sectional.rl_training import train_portfolio_rl

    tickers, epochs, end = _portfolio_config(context)
    return train_portfolio_rl(tickers, context.data_dir, context.artifact_dir, epochs=epochs, end=end)


def builtin_algorithms() -> tuple[TrainingAlgorithm, ...]:
    """Return the standard algorithms without importing optional training dependencies."""
    return (
        _BuiltinAlgorithm(PORTFOLIO_RL_ID, "Портфельная RL-модель", _train_portfolio_rl),
        _BuiltinAlgorithm(CROSS_SECTIONAL_ID, "Кросс-секционная модель", _train_cross_sectional),
        _BuiltinAlgorithm("train_alpha_rank", "Rank Alpha", _train_alpha_rank),
        _BuiltinAlgorithm("nested_wf_rank", "Nested Walk-Forward Rank", _nested_wf_rank),
        _BuiltinAlgorithm("train_rl_sweep", "RL Sweep", _train_rl_sweep),
        _BuiltinAlgorithm(NOTE_TORCH_ID, "NoteTorch", _train_note_torch),
    )
