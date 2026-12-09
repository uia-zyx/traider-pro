from __future__ import annotations

from traider.data.bcs_fetch import _extract_candles, interval_to_bcs_tf


def test_interval_mapping():
    assert interval_to_bcs_tf(1) == "M1"
    assert interval_to_bcs_tf(10) == "M5"
    assert interval_to_bcs_tf(60) == "H1"
    assert interval_to_bcs_tf(24) == "D"


def test_extract_candles_variants():
    raw = {
        "candles": [
            {
                "dateTime": "2024-01-01T10:00:00Z",
                "open": 1,
                "high": 2,
                "low": 0.5,
                "close": 1.5,
                "volume": 10,
            }
        ]
    }
    rows = _extract_candles(raw)
    assert len(rows) == 1
    assert rows[0]["close"] == 1.5
