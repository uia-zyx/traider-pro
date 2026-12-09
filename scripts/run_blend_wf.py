"""Replay a causal trend/alpha blend from a verified nested walk-forward report."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from traider.alpha.blend_trend_alpha import equal_risk_blend_rets
from traider.data.moex import load_backup_ohlcv
from traider.data.resample import resample_ohlcv
from traider.eval.metrics import sharpe_from_returns
from traider.portfolio.engine import PortfolioEngine, backtest_alpha_portfolio
from traider.rl.trend_ensemble import ensemble_signal

ALPHA_PROTOCOL = "nested_label_end_v1"
TREND_THRESHOLD = 0.15
TREND_WARMUP_BARS = 256
COST_KEYS = ("fee_rate", "slippage", "overnight_borrow_rate", "overnight_short_rate")


class _TrendBook(PortfolioEngine):
    """Fixed 1/N active positions from the trend rule and unallocated cash."""

    def weights_from_scores(
        self, proba: np.ndarray, atr_pct: np.ndarray, **kwargs,
    ) -> np.ndarray:
        if self.risk.halted:
            return np.zeros_like(proba)
        return np.sign(proba - 0.5) / len(proba)


def _windows(alpha: dict) -> tuple[list[dict], int]:
    if (alpha.get("protocol") or {}).get("version") != ALPHA_PROTOCOL:
        raise ValueError("rebuild the alpha report using the current nested walk-forward protocol")
    periods = []
    months = (alpha.get("params") or {}).get("test_months")
    if not isinstance(months, int) or months < 1:
        raise ValueError("alpha report must declare the number of months per test fold")
    for item in alpha["folds"]:
        if item.get("ret") is None or not np.isfinite(item["ret"]):
            raise ValueError("alpha report has a fold without a finite out-of-sample return")
        start = pd.Timestamp(item["test_start"])
        end = pd.Timestamp(item["test_end"])
        if start != start.normalize().replace(day=1) or end != start + pd.DateOffset(months=months):
            raise ValueError("alpha report test folds must be full calendar windows of equal length")
        if periods and start != periods[-1]["end"]:
            raise ValueError("alpha report test windows must be consecutive and nonoverlapping")
        periods.append({"start": start, "end": end, "alpha_ret": float(item["ret"])})
    if not periods:
        raise ValueError("alpha report has no completed test windows")
    return periods, months


def _load_trend_books(
    data_dir: Path, tickers: list[str], start: pd.Timestamp, end: pd.Timestamp,
) -> dict[str, pd.DataFrame]:
    out = {}
    for ticker in tickers:
        frame = load_backup_ohlcv(ticker, data_dir, interval=60)
        if frame is None or frame.empty:
            raw = load_backup_ohlcv(ticker, data_dir, interval=10)
            if raw is None or raw.empty:
                raise ValueError(f"{ticker}: no local 60m or 10m MOEX archive")
            frame = resample_ohlcv(raw, 60)
        frame = frame.set_index("begin").sort_index().loc[lambda b: b.index < end]
        if (
            frame.empty or int((frame.index < start).sum()) <= TREND_WARMUP_BARS
            or frame.index[-1] < end - pd.Timedelta(days=7)
        ):
            raise ValueError(f"{ticker}: archive does not cover the full blend period and trend warm-up")
        strength = ensemble_signal(frame["close"].to_numpy(dtype=float))
        frame["trend_score"] = np.where(
            strength > TREND_THRESHOLD, 0.85, np.where(strength < -TREND_THRESHOLD, 0.15, 0.5),
        )
        out[ticker] = frame
    return out


def _trend_returns(
    books: dict[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp,
    costs: dict[str, float],
) -> dict:
    frames = {ticker: book.loc[(book.index >= start) & (book.index < end)] for ticker, book in books.items()}
    for ticker, frame in frames.items():
        if (
            frame.empty or frame.index[0] > start + pd.Timedelta(days=7)
            or frame.index[-1] < end - pd.Timedelta(days=7)
        ):
            raise ValueError(f"{ticker}: incomplete trend window beginning {start.date()}")
    scores = {ticker: frame["trend_score"].to_numpy() for ticker, frame in frames.items()}
    return backtest_alpha_portfolio(
        frames, scores, tickers=list(books), engine=_TrendBook(
            **costs, rebalance_every=1, weight_eps=0.0,
        ),
        reserve_exit_cost=True,
    )


def run_blend(alpha: dict, data_dir: Path) -> dict:
    windows, months = _windows(alpha)
    params = alpha["params"]
    tickers = list(params.get("tickers") or [])
    if not tickers or len(set(tickers)) != len(tickers):
        raise ValueError("alpha report must declare its unique ticker universe")
    costs = {key: float(params[key]) for key in COST_KEYS}
    if not all(0.0 <= cost <= 1.0 for cost in costs.values()):
        raise ValueError("alpha report has invalid execution costs")
    books = _load_trend_books(data_dir, tickers, windows[0]["start"], windows[-1]["end"])
    for window in windows:
        start, end = window["start"], window["end"]
        result = _trend_returns(books, start, end, costs)
        window.update(
            start=start.date().isoformat(), end=end.date().isoformat(),
            trend_ret=result["ret"], trend_orders=result["n_trades"], trend_days=result["n_days"],
        )

    alpha_returns = [item["alpha_ret"] for item in windows]
    trend_returns = [item["trend_ret"] for item in windows]
    periods_per_year = 12.0 / months
    lookback_periods = max(3, 12 // months)
    blend = equal_risk_blend_rets(
        alpha_returns, trend_returns,
        periods_per_year=periods_per_year, lookback_periods=lookback_periods,
    )
    for window, weight, ret in zip(windows, blend["alpha_weights"], blend["rets"], strict=True):
        window.update(w_alpha=weight, w_trend=1.0 - weight, blend_ret=ret)
    return {
        "evidence": "chronological_research",
        "protocol": {
            "selection": "trailing_completed_period_inverse_volatility",
            "weight_calibration_periods": lookback_periods,
            "execution": "next_open_with_previous_completed_bar_liquidity_and_exit_reserve",
            "trend_bars_minutes": 60,
            "trend_rebalance_bars": 1,
            "trend_max_gross": 1.0,
            "test_period_months": months,
            "sharpe_periods_per_year": periods_per_year,
            "trend_costs": costs,
        },
        "tickers": tickers,
        "alpha_sharpe": sharpe_from_returns(np.asarray(alpha_returns), periods_per_year=periods_per_year),
        "trend_sharpe": sharpe_from_returns(np.asarray(trend_returns), periods_per_year=periods_per_year),
        "blend": blend,
        "windows": windows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha-report", type=Path, default=Path("logs/nested_wf_rank/latest.json"))
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("DATA_DIR", "data")))
    parser.add_argument(
        "--out", type=Path, default=Path("logs/nested_wf_rank/causal_blend_volscale_trend.json"),
    )
    args = parser.parse_args()
    alpha = json.loads(args.alpha_report.read_text(encoding="utf-8"))
    report = run_blend(alpha, args.data_dir)
    body = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(body + "\n", encoding="utf-8")
    print(body, flush=True)


if __name__ == "__main__":
    main()
