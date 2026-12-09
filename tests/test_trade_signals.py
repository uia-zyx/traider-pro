from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from traider.live.auto import AutoLiveEngine, _merge_signal_portfolio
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


@pytest.fixture
def note_snapshot(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from traider.models.note.architecture import MultiAssetTradingNet
    from traider.models.note.features import FEATURE_NAMES
    from traider.signals import note_torch

    ckpt = tmp_path / "note.pt"
    model = MultiAssetTradingNet(num_assets=2, mkt_features=len(FEATURE_NAMES), window_size=8)
    torch.save({
        "model": model.state_dict(), "tickers": ["SBER", "LKOH"], "cfg": {"window_size": 8},
        "feat_names": FEATURE_NAMES, "best_conf": 0.0, "max_slots": 2,
    }, ckpt)
    monkeypatch.setattr(
        MultiAssetTradingNet, "act_live",
        lambda _self, mkt, *_args, **_kwargs: (torch.tensor([[1, 2]], device=mkt.device), None, None),
    )
    index = pd.date_range("2026-12-08 09:00", periods=121, freq="10min")
    close = 100.0 + np.sin(np.arange(len(index)) / 5.0)
    frame = pd.DataFrame({
        "open": close - 0.05, "high": close + 0.15, "low": close - 0.20, "close": close,
        "volume": 100 + np.arange(len(index)) % 13,
    }, index=index)
    as_of = index[-1].tz_localize("Europe/Moscow") + pd.Timedelta(minutes=1)
    frames = {"SBER": frame, "LKOH": (frame.iloc[:-1] * 2).tz_localize("Europe/Moscow").tz_convert("UTC")}
    return note_torch, ckpt, frames, as_of


def test_note_scores_same_completed_bar_and_keeps_zero_conf(note_snapshot):
    note, ckpt, frames, as_of = note_snapshot
    tickers, scores, meta = note.score_ohlcv_panel(frames, ckpt=ckpt, as_of=as_of, device="cpu")
    assert tickers == ["SBER", "LKOH"]
    assert scores.tolist() == [0.0, 1.0]
    assert meta["conf"] == 0.0
    assert meta["bar_close_time"] == (as_of - pd.Timedelta(minutes=1)).isoformat()
    assert meta["prices"]["SBER"] == frames["SBER"]["close"].iloc[-2]
    assert meta["prices"]["LKOH"] == frames["LKOH"]["close"].iloc[-1]
    assert all(v > 0.0 for v in meta["atr_pct"].values())
    assert meta["inference_mode"] == "snapshot"
    assert meta["recurrent_state"] is False


def test_note_rejects_lagging_missing_and_bad_latest_frames(note_snapshot):
    note, ckpt, frames, as_of = note_snapshot
    with pytest.raises(RuntimeError, match="нет баров для LKOH"):
        note.score_ohlcv_panel({"SBER": frames["SBER"]}, ckpt=ckpt, as_of=as_of)
    with pytest.raises(RuntimeError, match="не совпадают по времени для LKOH"):
        note.score_ohlcv_panel(frames, ckpt=ckpt, as_of=as_of + pd.Timedelta(minutes=10))
    with pytest.raises(RuntimeError, match="устарела"):
        note.score_ohlcv_panel(
            {**frames, "SBER": frames["SBER"].iloc[:-1]}, ckpt=ckpt,
            as_of=as_of + pd.Timedelta(minutes=30),
        )
    frames["LKOH"].iloc[-1, frames["LKOH"].columns.get_loc("close")] = 0.0
    with pytest.raises(RuntimeError, match="непригодна для LKOH"):
        note.score_ohlcv_panel(frames, ckpt=ckpt, as_of=as_of)


def test_note_auto_proposal_is_diagnostic_and_requires_exact_universe(note_snapshot, monkeypatch):
    note, ckpt, frames, as_of = note_snapshot
    import traider.broker.bcs
    import traider.data.moex

    class OfflineSession:
        connected = False

    monkeypatch.setattr(traider.broker.bcs, "get_live_session", lambda: OfflineSession())
    monkeypatch.setattr(traider.data.moex, "fetch_tqbr_board_ref", lambda: [])
    monkeypatch.setenv("CHECKPOINT_DIR", str(ckpt.parent))
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz=None: as_of.tz_convert(tz) if tz else as_of)
    engine = AutoLiveEngine()
    monkeypatch.setattr(engine, "_load_ohlcv_frames", lambda *args, **kwargs: frames)
    with pytest.raises(ValueError, match="выберите SBER, LKOH"):
        engine.score(signal="note", model_path=ckpt.name, tickers=["SBER", "GAZP"])
    result = engine.propose(signal="note_torch", model_path=ckpt.name, tickers=["lkoH", "sber"],
                            cash=1_000_000, portfolio_cfg={"leverage": 1.0})
    assert result["model_path"] == str(ckpt)
    assert result["scored_at"] == as_of.timestamp()
    assert result["targets"][0]["ticker"] == "SBER"
    assert result["targets"][0]["score"] == 0.0
    assert result["weights"]["SBER"] == 0.0
    assert result["weights"]["LKOH"] > 0.0
    assert result["orders"] == []
    assert result["execution_supported"] is False
    assert not (ckpt.parent / "live_trace.json").exists()


def test_note_auto_execution_never_falls_back_to_alpha():
    engine = AutoLiveEngine()
    with pytest.raises(RuntimeError, match="Автоисполнение требует состояния"):
        engine.start(signal="note")
    engine.signal = "note_torch"
    with pytest.raises(RuntimeError, match="Автоисполнение требует состояния"):
        engine.run_once()


def test_auto_uses_saved_fallback_only_when_selection_is_omitted(tmp_path, monkeypatch):
    from traider.data.runtime_state import LIQUID_UNIVERSE, state_path, write_json_atomic

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    write_json_atomic(state_path(LIQUID_UNIVERSE), {"tickers": ["SBER", "LKOH"]})
    engine = AutoLiveEngine()
    assert engine._resolve_tickers(None) == ["SBER", "LKOH"]
    assert engine._resolve_tickers([], model_tickers=["GAZP", "VTBR"]) == []
    assert engine._resolve_tickers(["SBER"], series_ticker="GAZP") == ["SBER"]


def test_auto_preserves_config_and_all_selected_tickers_in_cycle(tmp_path, monkeypatch):
    import traider.broker.bcs

    class VirtualSession:
        connected = True
        trading_mode = "virtual"

    monkeypatch.setattr(traider.broker.bcs, "get_live_session", lambda: VirtualSession())
    engine = AutoLiveEngine()
    monkeypatch.setattr(engine, "_spawn_loop", lambda: None)
    monkeypatch.setattr(engine, "_ensure_loop", lambda: None)
    observed = {}

    def propose(**kwargs):
        observed.update(kwargs)
        return {"ok": True, "orders": []}

    monkeypatch.setattr(engine, "propose", propose)
    monkeypatch.setattr(engine, "execute", lambda **_: {"ok": True})
    model = tmp_path / "alpha.joblib"
    model.touch()
    tickers = [f"TEST{i:02}" for i in range(25)]
    overrides = {"weight_mode": "topk", "rebalance_every": 33, "topk_long": 2, "use_meta_size": False}
    with pytest.raises(RuntimeError, match="≥2 выбранных"):
        engine.start(model_path=model, tickers=[])
    engine.start(model_path=model, tickers=tickers, portfolio_cfg=overrides)
    assert engine.run_once()["ok"]
    assert observed["tickers"] == tickers
    assert observed["portfolio_cfg"] == overrides
    assert engine.run_once(tickers=[])["ok"]
    assert observed["tickers"] == []
