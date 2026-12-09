from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from traider.data import speculate_screen as mod


def test_score_frame_prefers_volatile():
    n = 1200
    rng = np.random.default_rng(0)

    def frame(noise: float) -> pd.DataFrame:
        ret = rng.normal(0.0, noise, size=n)
        close = 100 * np.cumprod(1.0 + ret)
        return pd.DataFrame(
            {
                "close": close,
                "high": close * 1.002,
                "low": close * 0.998,
                "volume": np.full(n, 80_000.0),
            }
        )

    hot = mod._score_frame(frame(0.02))
    quiet = mod._score_frame(frame(0.001))
    assert hot is not None and quiet is not None
    assert hot["score"] > quiet["score"]


def test_local_discovery_and_interval_suffixes(tmp_path: Path, monkeypatch):
    backup = tmp_path / "moex_universe_backup" / "parquet"
    backup.mkdir(parents=True)
    # no pyarrow required — only path discovery
    (backup / "SBER_10m.parquet").write_bytes(b"x")
    (backup / "GAZP_1h.parquet").write_bytes(b"x")
    monkeypatch.setattr(mod, "_data_roots", lambda data_dir: [tmp_path / "moex_universe_backup"])
    assert mod._local_tickers(tmp_path) == ["GAZP", "SBER"]
    assert mod._find_local_bar(tmp_path, "GAZP", "1h").name == "GAZP_1h.parquet"
    assert mod._find_local_bar(tmp_path, "SBER", "1h").name == "SBER_10m.parquet"


def test_offline_screen_resamples_local_10_minute_bars(tmp_path: Path):
    root = tmp_path / "moex_universe_backup" / "parquet"
    root.mkdir(parents=True)
    time = pd.date_range("2024-01-01", periods=960, freq="10min")
    close = np.linspace(100, 125, len(time))
    pd.DataFrame({
        "begin": time, "open": close, "high": close * 1.01, "low": close * 0.99,
        "close": close, "volume": 1000,
    }).to_parquet(root / "SBER_10m.parquet")
    rows = mod.screen_speculate(tmp_path, fetch_remote=False, interval="1h", min_bars=80)
    assert len(rows) == 1
    assert rows[0]["ticker"] == "SBER"
    assert rows[0]["board_score"] is None
    assert rows[0]["bars"] == 160
