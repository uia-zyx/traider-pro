from __future__ import annotations

from pathlib import Path

from traider.live.orderbook_recorder import append_snapshot


def test_append_snapshot_writes_jsonl(tmp_path: Path):
    p = append_snapshot(tmp_path, "SBER", {"bids": [[100, 1]], "asks": [[101, 2]]})
    assert p.exists()
    lines = p.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert "SBER" in lines[0]
