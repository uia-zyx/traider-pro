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


def test_iter_parquet_parses_10m_suffix(tmp_path: Path, monkeypatch):
    backup = tmp_path / "moex_universe_backup" / "parquet"
    backup.mkdir(parents=True)
    # no pyarrow required — only path discovery
    (backup / "SBER_10m.parquet").write_bytes(b"x")
    (backup / "GAZP_1h.parquet").write_bytes(b"x")
    monkeypatch.setattr(mod, "_data_roots", lambda data_dir: [tmp_path / "moex_universe_backup"])
    items = mod._iter_parquet(tmp_path)
    tickers = {t for t, _ in items}
    assert "SBER" in tickers
    assert "GAZP" in tickers
