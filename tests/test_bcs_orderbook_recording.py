"""BCS OrderBookFeed → JSONL recorder wiring."""
from __future__ import annotations

from pathlib import Path

from traider.broker.bcs.market_ws import OrderBookFeed


class _DummyClient:
    def auth_header(self):
        return {}


def test_handle_orderbook_writes_jsonl(tmp_path: Path):
    feed = OrderBookFeed(_DummyClient())  # type: ignore[arg-type]
    feed.record_root = str(tmp_path)
    feed._handle_one(
        {
            "responseType": "OrderBook",
            "ticker": "SBER",
            "classCode": "TQBR",
            "depth": 5,
            "dateTime": "2026-12-03T12:00:00Z",
            "bids": [{"price": 100, "quantity": 1}],
            "asks": [{"price": 101, "quantity": 2}],
        }
    )
    day_dirs = list(tmp_path.glob("orderbook/*"))
    assert day_dirs, "expected orderbook/YYYYMMDD dir"
    files = list(day_dirs[0].glob("SBER.jsonl"))
    assert files
    text = files[0].read_text(encoding="utf-8")
    assert "SBER" in text and "bcs_ws" in text
