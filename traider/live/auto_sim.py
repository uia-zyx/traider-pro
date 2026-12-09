"""Historical auto-trade simulation: same signals/engine as live auto, date window."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.data.runtime_state import LIQUID_UNIVERSE, read_json_object, resolve_state_path
from traider.logutil import get_logger
from traider.live.auto import _engine_from_cfg, _merge_signal_portfolio, resolve_model_path
from traider.portfolio.engine import backtest_alpha_portfolio

log = get_logger("traider.live.auto_sim")


def _sims_root() -> Path:
    return Path(os.environ.get("LOG_DIR", "logs/traider")).parent / "sims"


def _parse_day(value: str, *, end: bool = False) -> pd.Timestamp:
    ts = pd.Timestamp(str(value).strip())
    if ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    ts = ts.normalize()
    if end:
        # inclusive calendar day → exclusive next midnight
        ts = ts + pd.Timedelta(days=1)
    return ts


def _needed_lookback(date_from: pd.Timestamp, requested: int) -> int:
    now = pd.Timestamp.utcnow().tz_localize(None).normalize()
    span = max(0, int((now - date_from).days))
    return max(int(requested), span + 90, 120)


def _slice_frames(
    frames: dict[str, pd.DataFrame],
    scores: dict[str, np.ndarray],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray]]:
    out_f: dict[str, pd.DataFrame] = {}
    out_s: dict[str, np.ndarray] = {}
    for t, df0 in frames.items():
        df = df0.copy()
        ix = pd.DatetimeIndex(pd.to_datetime(df.index))
        if getattr(ix, "tz", None) is not None:
            ix = ix.tz_convert(None)
        df.index = ix
        mask = (ix >= start) & (ix < end)
        if int(mask.sum()) < 20:
            continue
        part = df.loc[mask].copy()
        sc = scores.get(t)
        if sc is not None and len(sc) == len(df):
            ser = pd.Series(np.asarray(sc, dtype=np.float64), index=ix)
        else:
            ser = pd.Series(0.5, index=ix, dtype=np.float64)
        out_s[t] = ser.reindex(part.index).ffill().fillna(0.5).to_numpy(np.float64)
        out_f[t] = part
    return out_f, out_s


def _score_alpha(
    model_path: str | Path,
    tickers: list[str],
    *,
    lookback_days: int,
) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray], str]:
    from traider.backtest.alpha_e2e import _build_scored_panel, _panel_to_frames

    path = resolve_model_path(model_path)
    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    panel = _build_scored_panel(path, data_dir, tickers, lookback_days=lookback_days)
    frames, scores = _panel_to_frames(panel)
    return frames, scores, str(path)


def simulate_auto(
    *,
    date_from: str,
    date_to: str,
    signal: str | None = None,
    tickers: list[str] | None = None,
    model: str | None = None,
    lookback_days: int = 400,
    initial_cash: float = 1_000_000.0,
    portfolio_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run offline auto portfolio over [date_from, date_to] and persist under logs/sims/."""
    start = _parse_day(date_from)
    end = _parse_day(date_to, end=True)
    if end <= start:
        raise ValueError("date_to должен быть ≥ date_from")

    sid = (signal or "alpha").strip().lower()
    if sid != "alpha":
        raise ValueError("Историческая симуляция терминала поддерживает Alpha")
    explicit_tickers = tickers is not None
    if tickers is None:
        universe = read_json_object(resolve_state_path(LIQUID_UNIVERSE))
        tickers = universe.get("tickers") or []
    use = list(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))
    if len(use) < 2:
        raise RuntimeError("нужно ≥2 тикера для симуляции авто")

    lb = _needed_lookback(start, lookback_days)
    sim_meta: dict[str, Any] = {}

    cfg = _merge_signal_portfolio(sid, portfolio_cfg)

    if not model:
        raise RuntimeError("укажите checkpoint модели (alpha)")
    frames, scores, model_path = _score_alpha(model, use, lookback_days=lb)
    frames, scores = _slice_frames(frames, scores, start, end)
    tickers_ok = [t for t in use if t in frames and t in scores]
    if explicit_tickers and len(tickers_ok) != len(use):
        missing = [t for t in use if t not in tickers_ok]
        raise ValueError(f"в окне {date_from}…{date_to} нет данных для выбранных тикеров: {', '.join(missing)}")
    if len(tickers_ok) < 2:
        raise RuntimeError(
            f"в окне {date_from}…{date_to} мало пересекающихся баров (≥2 тикера)"
        )

    if cfg.pop("auto_leverage", False):
        # Paper/catalog may already carry a chase recipe (e.g. L23). Keep it for offline sim
        # instead of clamping to broker-style ×5 — UI «Авто» then reproduces the HIT path.
        paper_lev = float(cfg.get("leverage") or 1.0)
        if paper_lev > 1.0:
            sim_meta = {
                **sim_meta,
                "leverage_info": {"leverage": paper_lev, "reason": "paper_cfg", "cap": paper_lev},
            }
        else:
            from traider.live.auto_leverage import pick_auto_leverage

            common = frames[tickers_ok[0]].index
            for ticker in tickers_ok[1:]:
                common = common.intersection(frames[ticker].index)
            if common.empty:
                raise ValueError("нет общего первого бара для выбора плеча")
            first = common.min()
            sample = [
                float(scores[ticker][frames[ticker].index.get_loc(first)])
                for ticker in tickers_ok
            ]
            lev_info = pick_auto_leverage(sample, max_leverage=25.0)
            cfg["leverage"] = float(lev_info["leverage"])
            sim_meta = {**sim_meta, "leverage_info": lev_info}

    eng = _engine_from_cfg(cfg)

    sims_root = _sims_root()
    sims_root.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.utcnow().strftime("%Y%m%dT%H%M%S%fZ")
    run_id = f"auto_sim_{stamp}"
    out = sims_root / run_id
    out.mkdir(parents=True, exist_ok=True)

    metrics = backtest_alpha_portfolio(
        frames,
        scores,
        tickers=tickers_ok,
        initial_capital=float(initial_cash),
        engine=eng,
        out_dir=out,
    )
    metrics.update(
        {
            "run_id": run_id,
            "run_dir": str(out),
            "kind": "auto_sim",
            "signal": sid,
            "model_path": model_path,
            "date_from": str(start.date()),
            "date_to": str((end - pd.Timedelta(days=1)).date()),
            "tickers": tickers_ok,
            "n_tickers": len(tickers_ok),
            "initial_cash": float(initial_cash),
            "evaluation_scope": "user_selected_window",
            "created_at": pd.Timestamp.utcnow().isoformat(),
            **sim_meta,
        }
    )
    (out / "e2e_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    # Preview for API response (UI table)
    trades_preview: list[dict[str, Any]] = []
    tr_path = out / "trades.parquet"
    if tr_path.exists():
        tdf = pd.read_parquet(tr_path)
        trades_preview = tdf.head(80).to_dict(orient="records")
    eq_preview: dict[str, Any] | None = None
    eq_path = out / "equity.parquet"
    if eq_path.exists():
        eq = pd.read_parquet(eq_path)
        step = max(1, len(eq) // 400)
        slim = eq.iloc[::step]
        eq_preview = {
            "time": slim["time"].astype(int).tolist(),
            "equity": slim["equity"].astype(float).tolist(),
            "n": int(len(eq)),
        }

    log.info(
        "auto_sim %s signal=%s bars≈%s ret=%s trades=%s",
        run_id,
        sid,
        metrics.get("n_bars") or metrics.get("bars"),
        metrics.get("ret"),
        metrics.get("n_trades"),
    )
    return {
        "ok": True,
        "run_id": run_id,
        "metrics": metrics,
        "trades": trades_preview,
        "trades_total": int(metrics.get("n_trades") or len(trades_preview)),
        "equity": eq_preview,
    }
