"""Score series must cover sim candle window (no early-bar holes)."""
from __future__ import annotations

import pytest

from traider.api.deps import checkpoint_dir, data_dir

from traider.api.routers.data import get_ohlc
from traider.live.auto import AutoLiveEngine


def test_score_series_covers_train_sim_window():
    mp = checkpoint_dir() / "alpha" / "alpha_rank_v3_vol.joblib"
    backup = data_dir() / "moex_universe_backup" / "parquet" / "SBER_10m.parquet"
    if not (mp.is_file() and backup.is_file()):
        pytest.skip("requires a trained alpha checkpoint and local MOEX history")
    ohlc = get_ohlc("SBER", limit=12000, interval=10, fetch=False, lookback_days=180)
    candles = ohlc["candles"]
    assert len(candles) > 1000

    eng = AutoLiveEngine()
    res = eng.score(
        model_path=mp,
        tickers=["SBER", "LKOH", "GMKN", "NVTK", "PLZL", "MTSS", "MOEX", "NLMK", "CHMF", "TATN"],
        lookback_days=400,
        series_ticker="SBER",
        series_limit=12000,
    )
    series = res.get("series") or []
    assert len(series) >= 8000, f"expected long series, got {len(series)}"

    t0, t1 = series[0]["time"], series[-1]["time"]
    # After clip-to-series, early candles should be coverable
    covered = [c for c in candles if t0 <= c["time"] <= t1]
    assert len(covered) >= 1000
    # First covered candle has a score within 3×10m
    c0 = covered[0]
    best = max((p for p in series if p["time"] <= c0["time"]), key=lambda p: p["time"])
    assert c0["time"] - best["time"] <= 1800
