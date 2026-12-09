from __future__ import annotations

import pandas as pd

from traider.api.routers.data import _downsample, get_ohlc


def test_downsample_keeps_tail_not_stride():
    idx = pd.date_range("2026-01-01", periods=5000, freq="10min")
    df = pd.DataFrame(
        {
            "begin": idx,
            "open": 1.0,
            "high": 1.1,
            "low": 0.9,
            "close": 1.0,
            "volume": 1.0,
        }
    )
    out = _downsample(df, 800)
    assert len(out) == 800
    # Native 10m spacing preserved (no stride → ~hourly gaps).
    delta = (out["begin"].iloc[1] - out["begin"].iloc[0]).total_seconds() / 60
    assert delta == 10
    assert out["begin"].iloc[-1] == df["begin"].iloc[-1]


def test_train_ohlc_uses_local_lookback(monkeypatch, tmp_path):
    idx = pd.date_range("2025-01-01", periods=20_000, freq="10min")
    df = pd.DataFrame(
        {
            "begin": idx,
            "open": 1.0,
            "high": 1.1,
            "low": 0.9,
            "close": range(len(idx)),
            "volume": 1.0,
        }
    )
    pq = tmp_path / "uploads"
    pq.mkdir()
    df.to_parquet(pq / "SBER.parquet")

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    # Avoid ISS even if someone flips fetch.
    out = get_ohlc("SBER", limit=5000, interval=10, fetch=False, lookback_days=5)
    assert out["source"].startswith("train")
    assert out["count"] <= 5000
    assert out["count"] > 10
    times = [c["time"] for c in out["candles"]]
    # ~10m gaps, not strided hours
    assert (times[1] - times[0]) == 600
    span_days = (times[-1] - times[0]) / 86400
    assert span_days <= 6.5
