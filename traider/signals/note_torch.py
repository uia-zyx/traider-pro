"""Live note-arch policy (BC→PPO two-stage checkpoint)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from traider.logutil import get_logger

log = get_logger("traider.signals.note_torch")

SIGNAL_ID = "note_torch"
_EXP = Path("experiments/study_note_torch_5")


def _ensure_exp_path() -> None:
    p = str(_EXP.resolve())
    if p not in sys.path:
        sys.path.insert(0, p)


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


def load_checkpoint(path: Path | str | None = None) -> dict[str, Any]:
    p = Path(path) if path else default_ckpt()
    if not p.is_file():
        raise FileNotFoundError(f"note_torch checkpoint missing: {p}")
    _ensure_exp_path()
    blob = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or "model" not in blob:
        raise RuntimeError(f"bad note checkpoint: {p}")
    return blob


def build_model(blob: dict[str, Any], device: str = "cpu"):
    _ensure_exp_path()
    from note_arch import MultiAssetTradingNet

    tickers = [str(t).upper() for t in (blob.get("tickers") or [])]
    cfg = blob.get("cfg") or {}
    W = int(cfg.get("window_size") or 16)
    Fdim = int(len(blob.get("feat_names") or []) or cfg.get("mkt_features") or 8)
    N = max(2, len(tickers) or int(cfg.get("num_assets") or 5))
    model = MultiAssetTradingNet(num_assets=N, mkt_features=Fdim, window_size=W)
    model.load_state_dict(blob["model"])
    model.to(device)
    model.eval()
    return model, tickers, cfg, blob


@torch.no_grad()
def score_ohlcv_panel(
    frames: dict[str, pd.DataFrame],
    *,
    ckpt: Path | str | None = None,
    device: str | None = None,
) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    """Return (tickers, scores[-1] in [-1,1], meta) from aligned OHLCV frames."""
    _ensure_exp_path()
    from features import FEATURE_NAMES, FEATURE_WARMUP_BARS, _features_one, normalize_panel

    blob = load_checkpoint(ckpt)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tickers_ckpt, cfg, blob = build_model(blob, device=dev)
    if len(tickers_ckpt) < 2:
        raise RuntimeError("note_torch: в checkpoint должно быть не менее двух тикеров")
    missing = [ticker for ticker in tickers_ckpt if ticker not in frames]
    if missing:
        raise RuntimeError(f"note_torch: нет баров для {missing}")
    use = tickers_ckpt

    W = int(cfg.get("window_size") or 16)
    max_slots = int(blob.get("max_slots") or cfg.get("max_slots") or min(3, len(use)))
    conf = float(blob.get("best_conf") or 0.08)

    feat_map: dict[str, pd.DataFrame] = {}
    close_map: dict[str, pd.Series] = {}
    open_map: dict[str, pd.Series] = {}
    for t in use:
        raw = frames[t].copy()
        if not isinstance(raw.index, pd.DatetimeIndex):
            if "begin" in raw.columns:
                raw["begin"] = pd.to_datetime(raw["begin"])
                raw = raw.set_index("begin")
            else:
                raw.index = pd.to_datetime(raw.index)
        raw = raw.sort_index()
        if raw.index.has_duplicates:
            raise RuntimeError(f"{t}: duplicate timestamps")
        need = ["open", "high", "low", "close", "volume"]
        for c in need:
            if c not in raw.columns:
                raise RuntimeError(f"{t}: missing {c}")
        feat_map[t] = _features_one(raw[need].astype(np.float64))
        close_map[t] = raw["close"].astype(np.float64)
        open_map[t] = raw["open"].astype(np.float64)

    idx = feat_map[use[0]].index
    for t in use[1:]:
        idx = idx.intersection(feat_map[t].index)
    X = np.stack(
        [feat_map[t].reindex(idx)[FEATURE_NAMES].to_numpy(np.float32) for t in use],
        axis=1,
    )
    P = np.stack([close_map[t].reindex(idx).to_numpy(np.float32) for t in use], axis=1)
    O = np.stack([open_map[t].reindex(idx).to_numpy(np.float32) for t in use], axis=1)
    valid = np.isfinite(X).all(axis=(1, 2)) & (
        np.isfinite(P) & (P > 0) & np.isfinite(O) & (O > 0)
    ).all(axis=1)
    if np.count_nonzero(valid) < FEATURE_WARMUP_BARS + W:
        raise RuntimeError("note_torch: мало пересекающихся баров для нормализации")
    X = normalize_panel(X[valid])
    idx = idx[valid]

    feats = torch.as_tensor(X[-W:], dtype=torch.float32, device=dev)
    # mkt: (1,1,N,W,F)
    mkt = feats.permute(1, 0, 2).unsqueeze(0).unsqueeze(0)
    port = torch.zeros(1, 1, len(use), 4, device=dev)
    actions, _v, _h = model.act_live(
        mkt,
        port,
        None,
        max_positions=max_slots,
        deterministic=True,
        conf_thresh=conf,
    )
    act = actions.squeeze(0).detach().cpu().numpy()  # 0 short, 1 flat, 2 long
    # Map to score in [-1,1] for portfolio engine
    scores = np.where(act == 2, 1.0, np.where(act == 0, -1.0, 0.0)).astype(np.float64)
    meta = {
        "signal": SIGNAL_ID,
        "tickers": use,
        "conf": conf,
        "max_slots": max_slots,
        "ckpt": str(default_ckpt() if ckpt is None else ckpt),
        "bar_time": str(idx[-1]),
    }
    return use, scores, meta
