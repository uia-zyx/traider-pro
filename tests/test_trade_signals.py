from __future__ import annotations

from traider.live.auto import _merge_signal_portfolio
from traider.signals.catalog import SIGNAL_CATALOG, get_signal, list_signals


def test_catalog_has_alpha_and_note():
    ids = {s["id"] for s in list_signals()}
    assert ids == {"alpha", "note_torch"}
    assert set(SIGNAL_CATALOG) == {"alpha", "note_torch"}
    assert get_signal(None)["id"] == "alpha"
    assert get_signal("alpha")["kind"] == "alpha"
    assert get_signal("note_torch")["kind"] == "policy"


def test_merge_alpha_defaults():
    cfg = _merge_signal_portfolio("alpha", {})
    assert cfg["signal"] == "alpha"


def test_merge_note_torch_defaults():
    cfg = _merge_signal_portfolio("note_torch", {})
    assert cfg["signal"] == "note_torch"
    assert cfg.get("weight_mode") == "topk"


def test_merge_unknown_signal_normalizes_to_alpha():
    cfg = _merge_signal_portfolio("unknown", {})
    assert cfg["signal"] == "alpha"


def test_merge_overrides_win():
    cfg = _merge_signal_portfolio(
        "alpha",
        {"weight_mode": "topk", "topk_long": 3, "leverage": 2.0},
    )
    assert cfg["signal"] == "alpha"
    assert cfg["weight_mode"] == "topk"
    assert cfg["topk_long"] == 3
    assert float(cfg["leverage"]) == 2.0
