"""Blend nested-WF alpha months with trend-ensemble months (equal risk)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from traider.alpha.blend_trend_alpha import equal_risk_blend_rets
from traider.rl.features import DEFAULT_TOP10, prepare_rl_packs
from traider.rl.trend_ensemble import ensemble_signal


def _load_trend_books(data_dir: Path) -> dict[str, tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]]:
    out: dict[str, tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]] = {}
    for ticker in DEFAULT_TOP10:
        try:
            packs = prepare_rl_packs(
                ticker,
                data_dir,
                lookback_days=1500,
                interval_minutes=60,
                holdout_months=0,
                val_months=1,
                use_alpha=False,
            )
        except Exception:
            continue
        frame = packs["frame"]
        close = frame["close"].to_numpy(dtype=float)
        sig = ensemble_signal(close)
        exp = np.where(sig > 0.15, 1.0, np.where(sig < -0.15, -1.0, 0.0))
        out[ticker] = (pd.DatetimeIndex(frame.index), close, exp.astype(float))
    return out


def _month_ret(
    books: dict[str, tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]],
    start: str,
    end: str,
) -> float:
    rets: list[float] = []
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    for _ticker, (idx, close, exp) in books.items():
        mask = (idx >= t0) & (idx < t1)
        if int(mask.sum()) < 20:
            continue
        c = close[mask]
        e = exp[mask]
        r = np.diff(c) / np.clip(c[:-1], 1e-8, None)
        pnl = e[:-1] * r
        fee = 0.0003 * np.abs(np.diff(e, prepend=e[0]))[:-1]
        net = pnl - fee
        rets.append(float(np.prod(1.0 + net) - 1.0))
    return float(np.mean(rets)) if rets else 0.0


def main() -> None:
    alpha_path = Path("logs/nested_wf_rank/full_volscale.json")
    alpha = json.loads(alpha_path.read_text(encoding="utf-8"))
    folds = [f for f in alpha["folds"] if f.get("ret") is not None]
    books = _load_trend_books(Path("data"))
    trend_rets: list[float] = []
    alpha_rets: list[float] = []
    for f in folds:
        start = str(f["test_start"])[:10]
        end = str(f["test_end"])[:10]
        tr = _month_ret(books, start, end)
        trend_rets.append(tr)
        alpha_rets.append(float(f["ret"]))
    blend = equal_risk_blend_rets(alpha_rets, trend_rets)
    # Annualized-ish monthly sharpe already in blend helper uses sqrt(12)
    out = {
        "alpha_mean_sharpe": alpha.get("mean_sharpe"),
        "alpha_mean_ret": alpha.get("mean_ret"),
        "trend_mean_ret": float(np.mean(trend_rets)),
        "trend_mean_sharpe": float(
            np.mean(trend_rets) / (np.std(trend_rets) + 1e-8) * np.sqrt(12)
        ),
        "blend": {k: blend[k] for k in blend if k != "rets"},
        "criterion_sharpe_ge_1": bool(blend["mean_sharpe"] >= 1.0),
        "n_months": len(folds),
    }
    Path("logs/nested_wf_rank/blend_volscale_trend.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
