"""One-shot scoring of NoteTorch checkpoints on complete MOEX candles."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

SIGNAL_ID = "note_torch"
_EXP = Path(__file__).resolve().parents[2] / "experiments" / "study_note_torch_5"
_MOEX_TZ = "Europe/Moscow"
_BAR_LENGTH = pd.Timedelta(minutes=10)
_MAX_CLOSE_LAG = pd.Timedelta(minutes=30)
_OHLCV = ["open", "high", "low", "close", "volume"]


def default_ckpt() -> Path:
    root = Path(os.environ.get("CHECKPOINT_DIR", "checkpoints"))
    for cand in (
        root / "note_torch" / "best.pt",
        root / "note_torch" / "note_rppo.pt",
        root / "note_torch_5" / "best.pt",
        root / "note_torch_5" / "note_rppo.pt",
        _EXP / "artifacts" / "note_torch_5" / "best.pt",
        _EXP / "artifacts" / "best.pt",
    ):
        if cand.is_file():
            return cand
    return root / "note_torch" / "best.pt"


def resolve_checkpoint(path: Path | str | None = None) -> Path:
    p = Path(path) if path and str(path).strip() else default_ckpt()
    if not p.is_absolute() and not p.is_file():
        candidate = Path(os.environ.get("CHECKPOINT_DIR", "checkpoints")) / p
        if candidate.is_file():
            return candidate
    if not p.is_file():
        raise FileNotFoundError(f"note_torch checkpoint missing: {p}")
    return p


def load_checkpoint(path: Path | str | None = None) -> dict[str, Any]:
    p = resolve_checkpoint(path)
    blob = torch.load(p, map_location="cpu", weights_only=True)
    if not isinstance(blob, dict) or not isinstance(blob.get("model"), dict):
        raise RuntimeError(f"bad note checkpoint: {p}")
    return blob


def checkpoint_tickers(blob: dict[str, Any]) -> list[str]:
    raw = blob.get("tickers")
    if not isinstance(raw, (list, tuple)) or not all(isinstance(t, str) for t in raw):
        raise RuntimeError("note_torch: в checkpoint отсутствует список тикеров")
    tickers = [t.strip().upper() for t in raw]
    if len(tickers) < 2 or len(set(tickers)) != len(tickers) or any(
        not t or "/" in t or "\\" in t or ".." in t for t in tickers
    ):
        raise RuntimeError("note_torch: в checkpoint нужны как минимум два уникальных тикера")
    return tickers


def normalize_ohlcv_frame(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Keep actual timestamps in Moscow time for feature sessions and bar freshness."""
    missing = [c for c in _OHLCV if c not in raw]
    if missing:
        raise RuntimeError(f"{ticker}: нет столбцов {', '.join(missing)}")
    labels = raw["begin"] if "begin" in raw else raw.index
    if pd.api.types.is_numeric_dtype(labels.dtype):
        raise RuntimeError(f"{ticker}: нет временных меток свечей")
    index = pd.DatetimeIndex(pd.to_datetime(labels))
    if index.hasnans or index.has_duplicates:
        raise RuntimeError(f"{ticker}: некорректные или повторяющиеся временные метки")
    normalized = raw[_OHLCV].astype(np.float64)
    normalized.index = index.tz_localize(_MOEX_TZ) if index.tz is None else index.tz_convert(_MOEX_TZ)
    return normalized.sort_index()


def build_model(blob: dict[str, Any], device: str = "cpu"):
    from traider.models.note.architecture import MultiAssetTradingNet
    from traider.models.note.features import FEATURE_NAMES

    tickers = checkpoint_tickers(blob)
    cfg = blob.get("cfg") or {}
    W = int(cfg.get("window_size") or 16)
    declared = blob.get("feat_names")
    if declared is not None and list(declared) != FEATURE_NAMES:
        raise RuntimeError("note_torch: признаки checkpoint не совпадают с текущей моделью")
    model = MultiAssetTradingNet(num_assets=len(tickers), mkt_features=len(FEATURE_NAMES), window_size=W)
    state = blob["model"]
    if any(not isinstance(t, torch.Tensor) or
           (t.is_floating_point() and not bool(torch.isfinite(t).all())) for t in state.values()):
        raise RuntimeError("note_torch: checkpoint содержит неконечные веса")
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, tickers, cfg, blob


@torch.no_grad()
def score_ohlcv_panel(
    frames: dict[str, pd.DataFrame],
    *,
    ckpt: Path | str | None = None,
    device: str | None = None,
    checkpoint: dict[str, Any] | None = None,
    as_of: pd.Timestamp | None = None,
) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    """Score one snapshot, optionally enforcing completed and fresh live bars."""
    from traider.models.note.features import (
        FEATURE_NAMES, FEATURE_WARMUP_BARS, _atr, _features_one, normalize_panel,
    )

    path = resolve_checkpoint(ckpt)
    blob = checkpoint if checkpoint is not None else load_checkpoint(path)
    use = checkpoint_tickers(blob)
    missing = [ticker for ticker in use if ticker not in frames]
    if missing:
        raise RuntimeError(f"note_torch: нет баров для {', '.join(missing)}")

    cfg = blob.get("cfg") or {}
    W = int(cfg.get("window_size") or 16)
    slots = int(blob.get("max_slots") or cfg.get("max_slots") or min(3, len(use)))
    max_slots = min(slots, len(use))
    conf_value = blob.get("best_conf")
    conf = float(conf_value) if conf_value is not None else 0.08
    if W < 5 or max_slots < 1 or not 0 <= conf <= 1:
        raise RuntimeError("note_torch: некорректные параметры checkpoint")

    now = pd.Timestamp(as_of) if as_of is not None else None
    if now is not None:
        now = now.tz_localize(_MOEX_TZ) if now.tz is None else now.tz_convert(_MOEX_TZ)

    raw_map: dict[str, pd.DataFrame] = {}
    feat_map: dict[str, pd.DataFrame] = {}
    for t in use:
        raw = normalize_ohlcv_frame(frames[t], t)
        if now is not None:
            raw = raw.loc[raw.index + _BAR_LENGTH <= now]
        if raw.empty:
            continue
        raw_map[t] = raw
    missing = [t for t in use if t not in raw_map]
    if missing:
        raise RuntimeError(f"note_torch: нет закрытых 10-минутных свечей для {', '.join(missing)}")
    latest = max(raw_map[t].index[-1] for t in use)
    lagging = [t for t in use if raw_map[t].index[-1] != latest]
    if lagging:
        raise RuntimeError(f"note_torch: последние закрытые свечи не совпадают по времени для {', '.join(lagging)}")
    close_time = latest + _BAR_LENGTH
    if now is not None and now - close_time > _MAX_CLOSE_LAG:
        raise RuntimeError(f"note_torch: закрытая свеча {close_time.isoformat()} устарела")
    invalid = []
    for t in use:
        bar = raw_map[t].iloc[-1].to_numpy(dtype=np.float64)
        if not np.isfinite(bar).all() or np.any(bar[:4] <= 0) or bar[4] < 0:
            invalid.append(t)
    if invalid:
        raise RuntimeError(f"note_torch: последняя свеча непригодна для {', '.join(invalid)}")
    for t in use:
        feat_map[t] = _features_one(raw_map[t])

    idx = feat_map[use[0]].index
    for t in use[1:]:
        idx = idx.intersection(feat_map[t].index)
    X = np.stack(
        [feat_map[t].reindex(idx)[FEATURE_NAMES].to_numpy(np.float32) for t in use],
        axis=1,
    )
    P = np.stack([raw_map[t]["close"].reindex(idx).to_numpy(np.float64) for t in use], axis=1)
    O = np.stack([raw_map[t]["open"].reindex(idx).to_numpy(np.float64) for t in use], axis=1)
    asset_valid = np.isfinite(X).all(axis=2) & np.isfinite(P) & (P > 0) & np.isfinite(O) & (O > 0)
    valid = asset_valid.all(axis=1)
    if not valid[-1]:
        invalid = [t for i, t in enumerate(use) if not asset_valid[-1, i]]
        raise RuntimeError(f"note_torch: последняя свеча непригодна для {', '.join(invalid)}")
    if np.count_nonzero(valid) < FEATURE_WARMUP_BARS + W:
        raise RuntimeError("note_torch: мало пересекающихся баров для нормализации")
    X = normalize_panel(X[valid])
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, _, _, _ = build_model(blob, device=dev)

    feats = torch.as_tensor(X[-W:], dtype=torch.float32, device=dev)
    # mkt: (1,1,N,W,F)
    mkt = feats.permute(1, 0, 2).unsqueeze(0).unsqueeze(0)
    port = torch.zeros(1, 1, len(use), 4, device=dev)
    actions, value, hidden = model.act_live(
        mkt,
        port,
        None,
        max_positions=max_slots,
        deterministic=True,
        conf_thresh=conf,
    )
    act = actions.squeeze(0).detach().cpu().numpy()  # 0 short, 1 flat, 2 long
    if act.shape != (len(use),) or not np.isin(act, [0, 1, 2]).all() or not all(
        field is None or bool(torch.isfinite(field).all()) for field in (value, hidden)
    ):
        raise RuntimeError("note_torch: модель вернула некорректный сигнал")
    # Map to score in [-1,1] for portfolio engine
    scores = np.where(act == 2, 1.0, np.where(act == 0, -1.0, 0.0)).astype(np.float64)
    atr_pct = {}
    for i, t in enumerate(use):
        raw = raw_map[t]
        atr_pct[t] = float(_atr(raw["high"], raw["low"], raw["close"]).iloc[-1] / P[-1, i])
    meta = {
        "signal": SIGNAL_ID,
        "tickers": use,
        "conf": conf,
        "max_slots": max_slots,
        "ckpt": str(path),
        "bar_time": latest.isoformat(),
        "bar_close_time": close_time.isoformat(),
        "time": int(close_time.timestamp()),
        "inference_mode": "snapshot",
        "recurrent_state": False,
        "portfolio_state": False,
        "normalization_bars": len(X),
        "prices": {t: float(P[-1, i]) for i, t in enumerate(use)},
        "atr_pct": atr_pct,
    }
    return use, scores, meta
