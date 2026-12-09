"""Installed and historical NoteTorch command-line entry points."""
from __future__ import annotations

import argparse
import json
import os
from importlib.resources import files
from pathlib import Path
from typing import Any

from .training import SHARPE_TARGET, train


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read an explicit config or the default preset included in the wheel."""
    source = Path(path) if path is not None else files(__package__).joinpath("default_config.json")
    cfg = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("NoteTorch config must be a JSON object")
    return cfg


def run_training(config: dict[str, Any]) -> dict[str, Any]:
    """Train NoteTorch and save the checkpoint, equity, result and report in the run directory."""
    cfg = dict(config)
    checkpoint_root = Path(os.environ.get("CHECKPOINT_DIR", "checkpoints"))
    out_dir = Path(cfg.get("out_dir") or (checkpoint_root / "note_torch_research"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg["out_dir"] = str(out_dir)

    result = train(cfg)
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    h = result["holdout"]
    bv = result.get("best_val") or {}
    acceptable = result["acceptable"]
    u1 = result.get("updates_stage1")
    u2 = result.get("updates_stage2")
    diag = ", ".join(result.get("diagnosis") or []) or "—"
    warm_start = "имитация стратегии моментума"
    if result["bc_target"] == "net_edge":
        horizons = ", ".join(str(horizon) for horizon in result["bc_horizons"])
        warm_start = f"чистый результат сделки на горизонтах {horizons} баров обучающего периода"
    robust = bv.get("robust_validation")
    validation_details = ""
    if robust:
        validation_details = (
            f"Медиана доходности по подокнам {robust['median_return']:.2%}. "
            f"Медиана превышения базовой стратегии {robust['median_excess_return']:.2%}."
        )
    last_year = h.get("trailing_year")
    annual_row = (
        f"{last_year['ret']:.2%}, просадка {last_year['max_dd']:.2%}, "
        f"{last_year['start']} — {last_year['end']}"
        if last_year is not None else "Недостаточно данных"
    )
    report = f"""# Note torch · two-stage (edge → safe)

Бумага: **{", ".join(result["tickers"])}** (N={result.get("n_tickers")}, slots={result.get("max_slots")})
Комиссия **{result["fee_rate"]}** и проскальзывание **{result["slippage"]}** на сделку.
Годовая ставка займа для шортов **{result["evaluation_protocol"]["short_borrow_rate"]:.1%}**.
Исполнение на открытии следующего бара. Sharpe рассчитан по дневным доходностям с годовым множителем √252 и безрисковой ставкой 0.
device `{result["device"]}` · stage1={u1} stage2={u2} · conf={result["best_conf"]} · sticky={result.get("best_sticky")}
bars train/val/ho: {result["train_bars"]} / {result["val_bars"]} / {result["holdout_bars"]}
Разметка для начального обучения: {warm_start}.
Выбранный чекпоинт: `{result["selected_checkpoint"]}`.
diagnosis: {diag}

## Валидация

| Метрика | Значение |
|---------|----------|
| Ret | {float(bv.get("ret") or 0):.2%} |
| Sharpe | {float(bv.get("sharpe") or 0):.2f} |
| Max DD | {float(bv.get("max_dd") or 0):.2%} |
| Trades | {bv.get("n_trades")} |
| Торговые дни | {bv.get("n_days")} |
| Пройдены фильтры валидации | {"да" if result["validation_eligible"] else "нет"} |

{validation_details}

## Holdout

| Метрика | Значение |
|---------|----------|
| Ret | **{float(h.get("ret") or 0):.2%}** |
| Sharpe | **{float(h.get("sharpe") or 0):.2f}** |
| Max DD | **{float(h.get("max_dd") or 0):.2%}** |
| Сделок | {h.get("n_trades")} |
| Торговые дни | {h.get("n_days")} |
| Active | {float(h.get("active_bar_frac") or 0):.2%} |
| Eq Buy&Hold | {float(h.get("buy_hold_eq_ret") or 0):.2%} |
| Приемлемо | **{"да" if acceptable else "нет"}** |
| Целевой Sharpe от {SHARPE_TARGET[0]:g} | **{"достигнут" if result["sharpe_target_reached"] else "ниже цели"}** |
| Последний полный год holdout | {annual_row} |

Порог уверенности и частота пересмотра выбраны среди {result["validation_candidates"]} вариантов на валидации. Политика оценена на holdout один раз.
"""
    (out_dir / "REPORT.md").write_text(report, encoding="utf-8")
    return result


def main(argv: list[str] | None = None, *, experiment_root: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate a NoteTorch policy")
    parser.add_argument("--config", help="JSON config path")
    args = parser.parse_args(argv)
    local_config = experiment_root / "config.json" if experiment_root is not None else None
    cfg = load_config(args.config or local_config)
    data_env = os.environ.get("DATA_DIR")
    if data_env:
        cfg["data_dir"] = data_env
    elif not cfg.get("data_dir") and experiment_root is not None:
        for candidate in (experiment_root / "data", Path("/app/data"), Path("data")):
            if candidate.exists():
                cfg["data_dir"] = str(candidate)
                break
    if experiment_root is not None and not cfg.get("out_dir"):
        root = Path(os.environ.get("CHECKPOINT_DIR") or (experiment_root / "artifacts"))
        cfg["out_dir"] = str(root / "note_torch_5")

    result = run_training(cfg)
    print(json.dumps({"ok": True, **result}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
