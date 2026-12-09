from __future__ import annotations

import pandas as pd

from traider.data import moex


def test_matching_backup_interval_is_used(monkeypatch, tmp_path):
    hourly_backup = pd.DataFrame({"begin": pd.date_range("2024-10-01", periods=50, freq="h")})

    def load(ticker, directory, *, interval):
        assert interval == 60
        return hourly_backup

    monkeypatch.setattr(moex, "load_backup_ohlcv", load)
    result = moex.load_ticker_ohlcv(
        "TEST", interval=60, lookback_days=2, date_to="2024-10-02", data_dir=tmp_path
    )
    assert len(result) == 48
    assert result["begin"].diff().iloc[1] == pd.Timedelta(hours=1)


def test_short_backup_requests_history_from_start(monkeypatch, tmp_path):
    monkeypatch.setattr(
        moex,
        "load_backup_ohlcv",
        lambda *args, **kwargs: pd.DataFrame({"begin": pd.date_range("2024-10-08", periods=50, freq="10min")}),
    )

    def fetch(ticker, interval, date_from, date_till):
        assert date_from == "2024-10-01"
        assert date_till == "2024-10-08"
        return pd.DataFrame({"begin": pd.date_range(date_from, periods=80, freq="10min")})

    monkeypatch.setattr(moex, "fetch_candles", fetch)
    result = moex.load_ticker_ohlcv(
        "TEST", interval=10, lookback_days=7, date_to="2024-10-08", data_dir=tmp_path
    )
    assert result["begin"].min() == pd.Timestamp("2024-10-01")
