"""Reproduce the portfolio RL risk-profile comparison before the annual test."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from traider.eval.metrics import sharpe_from_returns
from traider.models.cross_sectional import rl_training as rl
from traider.models.cross_sectional.dataset import DailyPanel, load_panel

DATA_END = "2025-12-05"
EPOCHS = 24
DEVELOPMENT = (
    ("2024-04-01", "2024-08-01"),
    ("2024-08-01", "2024-12-01"),
    ("2024-12-01", "2025-04-01"),
    ("2025-04-01", "2025-07-01"),
)
CONFIRMATION = (("2025-07-01", "2025-10-01"), ("2025-10-01", "2025-12-06"))


@dataclass(frozen=True)
class RiskProfile:
    gamma: float
    downside_penalty: float = 0.25
    exposure_penalty: float = 0.0
    history_sessions: int | None = None


PROFILES = {
    "original": RiskProfile(0.80),
    "small_gamma": RiskProfile(0.40),
    "risk_gamma_40": RiskProfile(0.40, 0.50),
    "risk_gamma_60": RiskProfile(0.60, 0.50, 0.10),
    "risk_margin": RiskProfile(0.80, 0.50, 0.25),
    "recent": RiskProfile(0.80, history_sessions=250),
    "recent_risk": RiskProfile(0.60, 0.50, 0.10, 250),
}


def _compare(
    panel: DailyPanel, tickers: list[str], portfolios: np.ndarray, raw: np.ndarray,
    windows: tuple[tuple[str, str], ...], profiles: dict[str, RiskProfile],
    cache: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray]]:
    cutoff = max(panel.dates.searchsorted(lo) for lo, _ in windows)
    indices = np.arange(rl.WARMUP + rl.STRIDE, cutoff - rl.STRIDE - 1, 2, dtype=int)
    cached_indices, cached_returns = cache if cache is not None else (np.empty(0, dtype=int), None)
    if not np.array_equal(indices[: len(cached_indices)], cached_indices):
        raise ValueError("Training dates do not align with earlier transition data")
    net_returns = rl._transition_rewards(panel, portfolios, indices[len(cached_indices):], tickers)
    if cached_returns is not None:
        net_returns = np.concatenate((cached_returns, net_returns))

    report = {}
    for name, profile in profiles.items():
        daily_returns = []
        folds = []
        for start, end in windows:
            lo, hi = panel.dates.searchsorted([start, end])
            mask = indices + rl.STRIDE + 1 < lo
            if profile.history_sessions is not None:
                mask &= indices >= lo - profile.history_sessions
            state, _, _ = rl._scale_states(raw, lo)
            if mask.sum() < 30 or hi - lo < 30:
                raise ValueError(f"Insufficient observations for {name} in the window {start} through {end}")
            model, _ = rl._fit_q(
                state, indices[mask], net_returns[mask], EPOCHS,
                gamma=profile.gamma, downside_penalty=profile.downside_penalty,
            )
            scores, exposure, _ = rl._policy(
                model, state[lo:hi], portfolios[lo:hi], exposure_penalty=profile.exposure_penalty,
            )
            result = rl._simulate(panel, slice(lo, hi), scores, exposure, tickers)
            metrics = result.to_metrics()
            folds.append({key: metrics[key] for key in (
                "start", "end", "ret", "sharpe", "max_dd", "n_days", "average_exposure", "invested_sessions",
            )})
            daily_returns.extend(result.equity / np.r_[result.initial_capital, result.equity[:-1]] - 1)
        n_days = sum(fold["n_days"] for fold in folds)
        report[name] = {
            "profile": asdict(profile),
            "return": float(np.prod(1 + np.asarray(daily_returns)) - 1),
            "sharpe": sharpe_from_returns(np.asarray(daily_returns)),
            "max_drawdown_worst_fold": min(fold["max_dd"] for fold in folds),
            "average_exposure": sum(fold["average_exposure"] * fold["n_days"] for fold in folds) / n_days,
            "average_window_exposure": float(np.mean([fold["average_exposure"] for fold in folds])),
            "invested_sessions": sum(fold["invested_sessions"] for fold in folds),
            "n_days": n_days,
            "windows": folds,
        }
    return report, (indices, net_returns)


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/research/portfolio-rl-moex-2026.json"))
    args = parser.parse_args()
    tickers = json.loads(args.config.read_text(encoding="utf-8"))["tickers"]
    torch.set_num_threads(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    panel = load_panel(tickers, args.data_dir, end=DATA_END, technical_indicators=True)
    if panel.dates[-1].date().isoformat() != DATA_END:
        raise ValueError(f"This comparison requires trading history through {DATA_END}")
    portfolios, raw = rl._portfolios(panel)
    development, transitions = _compare(panel, tickers, portfolios, raw, DEVELOPMENT, PROFILES)
    _save(args.out_dir / "development.json", development)
    candidates = [name for name, stats in development.items() if name != "original" and stats["average_window_exposure"] >= 0.20]
    if not candidates:
        _save(args.out_dir / "decision.json", {"candidate": None, "reason": "no profile reached 20% exposure"})
        return 1
    winner = max(candidates, key=lambda name: development[name]["sharpe"])
    decision = {
        "cutoff": DATA_END, "tickers": tickers, "candidate": winner, "profile": asdict(PROFILES[winner]),
        "selection": "highest development Sharpe at mean window exposure >= 20%",
    }
    _save(args.out_dir / "decision.json", decision)
    confirmation, _ = _compare(
        panel, tickers, portfolios, raw, CONFIRMATION,
        {"original": PROFILES["original"], winner: PROFILES[winner]}, transitions,
    )
    baseline, candidate = confirmation["original"], confirmation[winner]
    checks = {
        "higher_sharpe": candidate["sharpe"] > baseline["sharpe"],
        "higher_return": candidate["return"] > baseline["return"],
        "smaller_worst_fold_drawdown": candidate["max_drawdown_worst_fold"] > baseline["max_drawdown_worst_fold"],
        "average_window_exposure_at_least_20pct": candidate["average_window_exposure"] >= 0.20,
    }
    result = {**decision, "checks": checks, "confirmed": all(checks.values()), "confirmation": confirmation}
    _save(args.out_dir / "confirmation.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "confirmation"}, ensure_ascii=False), flush=True)
    return 0 if result["confirmed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
