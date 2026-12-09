from __future__ import annotations

import sqlite3

import pandas as pd
import pytest

from scripts.moex_backup import download_universe
from traider.cli import main
from traider.data.moex import load_backup_ohlcv


def test_download_custom_ticker_and_load_native_hour_archive(monkeypatch, tmp_path):
    invocations = []
    candles = pd.DataFrame({
        "begin": pd.date_range("2025-01-03 10:00", periods=2, freq="h"),
        "open": [100.0, 101.0], "high": [101.0, 102.0], "low": [99.0, 100.0],
        "close": [100.0, 101.0], "volume": [20, 30], "value": [2000, 3030],
    })

    def fetch(ticker, aliases, interval, date_from, date_till, session, *, board):
        invocations.append((ticker, interval, board))
        return ticker, candles

    monkeypatch.setattr(download_universe, "resolve_ticker", fetch)
    monkeypatch.setattr(download_universe, "TICKER_SLEEP", 0)
    args = [
        "download_universe", "--data-dir", str(tmp_path), "--tickers", "gazp,GAZP",
        "--board", "tqbr", "--intervals", "60", "--from", "2025-01-01", "--till", "2025-01-04",
    ]
    monkeypatch.setattr("sys.argv", args)
    assert download_universe.main() == 0
    assert invocations == [("GAZP", 60, "TQBR")]
    pd.testing.assert_frame_equal(load_backup_ohlcv("GAZP", tmp_path, interval=60), candles)
    assert load_backup_ohlcv("GAZP", tmp_path, interval=10) is None

    args[-1] = "2025-01-05"
    assert download_universe.main() == 0
    assert invocations == [("GAZP", 60, "TQBR")]
    db_path = tmp_path / "moex_universe_backup" / "moex_universe.sqlite"
    with sqlite3.connect(db_path) as db:
        assert db.execute("SELECT date_till FROM download_meta").fetchone() == ("2025-01-04",)


def test_backtest_rl_cli_uses_saved_policy_settings_unless_overridden(monkeypatch, tmp_path):
    pytest.importorskip("stable_baselines3")
    from traider.rl import backtest

    captured = []
    monkeypatch.setattr(backtest, "backtest_policy", lambda **kwargs: captured.append(kwargs) or {"ok": True})

    main(["backtest-rl", "--model", "lkoh.zip"])
    assert captured[-1]["ticker"] is None
    assert captured[-1]["holdout_months"] is None

    cfg = tmp_path / "override.json"
    cfg.write_text('{"ticker": "LKOH", "holdout_months": 3}', encoding="utf-8")
    main(["backtest-rl", "--model", "lkoh.zip", "-c", str(cfg)])
    assert captured[-1]["ticker"] == "LKOH"
    assert captured[-1]["holdout_months"] == 3


def test_cli_rejects_missing_explicit_config(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["build-features", "-c", str(tmp_path / "missing.json")])
    assert exc.value.code == 2
