from datetime import datetime, timezone

import pandas as pd
from fastapi.testclient import TestClient

from traider.api.app import create_app
from traider.markets import providers


def test_market_catalog_and_unsupported_interval():
    client = TestClient(create_app())
    catalog = client.get("/api/markets/providers").json()["providers"]
    assert {provider["id"] for provider in catalog} == {"moex", "binance", "kraken"}
    response = client.get("/api/markets/candles?provider=kraken&symbol=xbtusd&interval=10m")
    assert response.status_code == 422


def test_binance_uses_closed_bars_sorted_and_deduplicated(tmp_path, monkeypatch):
    stamp = 1_700_000_000

    def row(t):
        return [t * 1000, "10", "12", "9", "11", "5", (t + 3600) * 1000 - 1]

    monkeypatch.setattr(providers, "_get", lambda *a, **k: [
        row(stamp + 3600), row(stamp), row(stamp), row(stamp + 7200),
    ])
    result = providers.get_candles(
        "binance", "BTCUSDT", "1h", 3, data_dir=tmp_path,
        now=datetime.fromtimestamp(stamp + 7200, tz=timezone.utc),
    )
    assert result.source == "exchange"
    assert [bar["time"] for bar in result.candles] == [stamp, stamp + 3600]
    assert result.candles[0]["volume"] == 5


def test_kraken_uses_volume_field_and_removes_last_bar(tmp_path, monkeypatch):
    monkeypatch.setattr(providers, "_get", lambda *a, **k: {
        "error": [], "result": {"last": 2, "XXBTZUSD": [
            [1, "10", "12", "9", "11", "10.5", "8", 4],
            [3601, "11", "13", "10", "12", "11.5", "9", 5],
        ]},
    })
    result = providers.get_candles("kraken", "XBTUSD", "1h", 2, data_dir=tmp_path)
    assert result.candles == [
        {"time": 1, "open": 10, "high": 12, "low": 9, "close": 11, "volume": 8},
    ]


def test_moex_archive_uses_moscow_timestamps_and_explicit_source(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    root = tmp_path / "moex_universe_backup" / "parquet"
    root.mkdir(parents=True)
    pd.DataFrame({
        "begin": pd.date_range("2024-01-03 10:00", periods=6, freq="10min"),
        "open": 10.0, "high": 12.0, "low": 9.0, "close": 11.0, "volume": 5,
    }).to_parquet(root / "SBER_10m.parquet")

    def offline(*_a, **_kw):
        raise providers.MarketProviderError("offline")

    monkeypatch.setattr(providers, "_moex", offline)
    client = TestClient(create_app())
    out = client.get("/api/markets/candles?provider=moex&symbol=sber&interval=1h").json()
    assert out["source"] == "archive"
    assert out["candles"][0]["time"] == datetime(2024, 1, 3, 7, tzinfo=timezone.utc).timestamp()
    assert out["candles"][0]["volume"] == 30
