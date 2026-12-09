"""Auto Live: trained alpha → portfolio weights → BCS orders (virtual/real)."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traider.alpha.panel_v4 import build_or_load_ticker_features
from traider.data.runtime_state import LIQUID_UNIVERSE, read_json_object, resolve_state_path
from traider.features.v4 import add_cross_sectional_ranks
from traider.logutil import get_logger
from traider.portfolio.engine import PortfolioEngine
from traider.portfolio.margin import discounts_array

log = get_logger("traider.live.auto")
_NOTE_SNAPSHOT_ONLY = (
    "NoteTorch доступна для просмотра снимка сигнала. "
    "Автоисполнение требует состояния политики и портфеля между барами."
)

_lock = threading.Lock()
_ENGINE: "AutoLiveEngine | None" = None


def _checkpoint_dir() -> Path:
    import os

    return Path(os.environ.get("CHECKPOINT_DIR", "checkpoints"))


def _data_dir() -> Path:
    import os

    return Path(os.environ.get("DATA_DIR", "data"))


def _load_bundle(path: Path) -> dict[str, Any]:
    import joblib

    p = Path(path)
    if p.suffix.lower() == ".zip" or "checkpoints/rl" in str(p).replace("\\", "/"):
        raise RuntimeError(
            "это RL-checkpoint (.zip), а не alpha joblib. "
            "Для режима «Своя» выберите α-модель или режим finrlx с alpha-скорами."
        )
    try:
        return joblib.load(p)
    except Exception as e:
        raise RuntimeError(f"не удалось загрузить alpha-модель {p}: {e}") from e


def _predict_bundle(bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    backend = str(bundle.get("backend", "lightgbm"))
    if "model" not in bundle:
        raise RuntimeError(
            "в checkpoint нет ключа model (нужен LightGBM/sklearn joblib, не RL zip)"
        )
    model = bundle["model"]
    if backend in {"lightgbm", "sklearn_reg", "numpy_reg"} or not hasattr(
        model, "predict_proba"
    ):
        p = np.asarray(model.predict(X), dtype=np.float64)
    else:
        p = np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)
    cal = bundle.get("calibrator")
    if cal is not None:
        p = np.asarray(cal.predict(p), dtype=np.float64)
    return p


def _default_model_path() -> Path:
    return _checkpoint_dir() / "alpha" / "alpha_v2.joblib"


def resolve_model_path(model: str | Path | None) -> Path:
    """Принимает abs path, id относительно CHECKPOINT_DIR или None → default."""
    if model is None or str(model).strip() == "":
        path = _default_model_path()
    else:
        raw = Path(str(model))
        if raw.is_file():
            path = raw
        else:
            # id вроде alpha/alpha_v2.joblib
            cand = _checkpoint_dir() / str(model).lstrip("/\\")
            path = cand if cand.is_file() else raw
    if not path.is_file():
        raise FileNotFoundError(f"модель не найдена: {model or path}")
    return path


def _load_portfolio_cfg() -> dict[str, Any]:
    """Prefer paper cfg when present; else classic portfolio.json."""
    for name in ("configs/portfolio_paper.json", "configs/portfolio.json"):
        path = Path(name)
        if not path.exists():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw.pop("note", None)
        raw["_cfg_file"] = name
        return raw
    return {}


def _merge_signal_portfolio(signal_id: str | None, portfolio_cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Merge signal defaults with optional/live portfolio cfg.

    Explicit ``portfolio_cfg`` wins. If omitted, load paper/portfolio file.
    When the requested signal differs from the file's ``signal``, engine knobs
    come from the signal catalog (file still supplies margin/discounts).
    """
    file_cfg = _load_portfolio_cfg()
    overrides = dict(portfolio_cfg or {})
    raw = (signal_id or overrides.get("signal") or file_cfg.get("signal") or "alpha")
    sid = str(raw).strip().lower()
    if sid in {"note", "note_torch", "rl_note"}:
        sid = "note_torch"
    elif sid != "alpha":
        sid = "alpha"
    cfg: dict[str, Any] = {}
    try:
        from traider.signals.catalog import get_signal

        sig = get_signal(sid)
        cfg.update(sig.get("default_portfolio") or {})
    except KeyError:
        pass
    same = str(file_cfg.get("signal") or "") in {"", sid}
    if same:
        cfg.update({k: v for k, v in file_cfg.items() if k not in {"note", "_cfg_file"}})
    else:
        for k in (
            "discounts",
            "default_discount",
            "margin_mode",
            "margin_budget",
            "leverage",
            "weight_eps",
            "fee_rate",
            "slippage",
            "max_bar_participation",
            "overnight_borrow_rate",
            "overnight_short_rate",
        ):
            if k in file_cfg:
                cfg[k] = file_cfg[k]
    cfg.update({k: v for k, v in overrides.items() if k not in {"note", "_cfg_file"}})
    cfg["signal"] = sid
    return cfg


def _engine_from_cfg(cfg: dict[str, Any]) -> PortfolioEngine:
    keys = (
        "enter_th",
        "exit_th",
        "topk_long",
        "topk_short",
        "rebalance_every",
        "max_w",
        "allow_short",
        "min_edge",
        "rank_mode",
        "min_cs_pct",
        "equal_weight",
        "ignore_regime",
        "min_score",
        "max_short_score",
        "no_entry_before_hour",
        "no_long_entry_before_hour",
        "no_new_long_below_med",
        "no_new_short_above_breadth",
        "no_new_entry_above_rvol",
        "sticky",
        "market_neutral",
        "rebalance_offset",
        "weight_eps",
        "weight_mode",
        "use_meta_size",
        "meta_enter_th",
        "leverage",
        "margin_mode",
        "margin_budget",
        "default_discount",
        "discounts",
        "fee_rate",
        "slippage",
        "max_bar_participation",
        "overnight_borrow_rate",
        "overnight_short_rate",
    )
    kw = {k: cfg[k] for k in keys if k in cfg}
    eng = PortfolioEngine(**kw)
    # Высокое плечо: шире kill-switch, иначе MDD сразу обнуляет книгу
    try:
        lev = float(getattr(eng, "leverage", 1.0) or 1.0)
        if lev >= 3.0:
            eng.risk.kill_dd = max(float(eng.risk.kill_dd), min(0.92, 0.45 + 0.05 * lev))
        if lev >= 5.0:
            eng.risk.kill_dd = max(float(eng.risk.kill_dd), 0.80)
        if lev >= 10.0:
            eng.risk.kill_dd = max(float(eng.risk.kill_dd), 0.95)
        if lev >= 20.0:
            eng.risk.kill_dd = max(float(eng.risk.kill_dd), 0.99)
    except Exception:
        pass
    return eng


class AutoLiveEngine:
    """Снимок модели → веса → предложения сделок (+ фоновый авто-цикл)."""

    def __init__(self) -> None:
        self.model_path: Path | None = None
        self.tickers: list[str] = []
        self.lookback_days: int = 400
        self.signal: str = "alpha"
        self.last_scores: dict[str, float] = {}
        self.last_weights: dict[str, float] = {}
        self.last_proposal: dict[str, Any] | None = None
        self.last_execute: dict[str, Any] | None = None
        self.last_error: str | None = None
        self.last_run_at: float | None = None
        self.running = False
        self._want_running = False  # True = крутить ∞ до явного stop()
        self.auto_interval_sec = 60
        self.auto_dry_run = True
        self.auto_allow_real = False
        self.auto_leverage = False
        self.auto_portfolio_cfg: dict[str, Any] = {}
        self.fixed_leverage: float | None = None  # если задано и не auto — форс ×L
        self.last_leverage_info: dict[str, Any] | None = None
        self._cfg_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._cycle = 0

    def _spawn_loop(self) -> None:
        """Поднять фоновый поток (бесконечный, пока _want_running)."""
        self._stop.clear()
        self.running = True

        def _loop() -> None:
            log.info(
                "auto loop ∞ start interval=%ss dry_run=%s allow_real=%s model=%s n=%s",
                self.auto_interval_sec,
                self.auto_dry_run,
                self.auto_allow_real,
                self.model_path,
                len(self.tickers),
            )
            while self._want_running and not self._stop.is_set():
                t0 = time.time()
                try:
                    self.run_once()
                    self.last_error = None
                except Exception as e:
                    self.last_error = str(e)
                    log.warning("auto cycle #%s failed: %s", self._cycle, e)
                pause = max(1.0, float(self.auto_interval_sec or 60))
                remain = max(0.0, pause - (time.time() - t0))
                if self._stop.wait(timeout=remain):
                    break
            self.running = False
            log.info("auto loop stopped after %s cycles", self._cycle)

        self._thread = threading.Thread(target=_loop, name="auto-live", daemon=True)
        self._thread.start()

    def _ensure_loop(self) -> None:
        """Если авто должен работать, а поток умер — поднять снова."""
        if not self._want_running:
            return
        alive = bool(self._thread and self._thread.is_alive())
        if not alive:
            log.warning("auto thread dead · respawning for ∞ run")
            self._spawn_loop()

    def status(self) -> dict[str, Any]:
        self._ensure_loop()
        alive = bool(self._thread and self._thread.is_alive())
        self.running = bool(self._want_running and alive)
        return {
            "model_path": str(self.model_path) if self.model_path else None,
            "tickers": list(self.tickers),
            "lookback_days": self.lookback_days,
            "signal": self.signal,
            "last_run_at": self.last_run_at,
            "last_error": self.last_error,
            "running": self.running,
            "thread_alive": alive,
            "want_running": self._want_running,
            "auto_interval_sec": self.auto_interval_sec,
            "auto_dry_run": self.auto_dry_run,
            "auto_allow_real": self.auto_allow_real,
            "auto_leverage": self.auto_leverage,
            "auto_portfolio_cfg": dict(self.auto_portfolio_cfg),
            "fixed_leverage": self.fixed_leverage,
            "leverage_info": self.last_leverage_info,
            "cycle": self._cycle,
            "n_scores": len(self.last_scores),
            "proposal": self.last_proposal,
            "last_execute": self.last_execute,
            "until": "stop",
        }

    def run_once(
        self,
        *,
        model_path: str | Path | None = None,
        tickers: list[str] | None = None,
        lookback_days: int | None = None,
        cash: float | None = None,
        dry_run: bool | None = None,
        allow_real: bool | None = None,
        signal: str | None = None,
        portfolio_cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Один полный цикл: propose → execute."""
        with self._cfg_lock:
            mp = model_path if model_path is not None else self.model_path
            tk = tickers if tickers is not None else list(self.tickers) or None
            lb = int(lookback_days if lookback_days is not None else self.lookback_days)
            do_dry = self.auto_dry_run if dry_run is None else bool(dry_run)
            do_real = self.auto_allow_real if allow_real is None else bool(allow_real)
            sid = signal or self.signal
            cfg = {**self.auto_portfolio_cfg, **(portfolio_cfg or {})}
            auto_lev, fixed_lev = self.auto_leverage, self.fixed_leverage

        if str(sid).strip().lower() in {"note", "note_torch", "rl_note"}:
            raise RuntimeError(_NOTE_SNAPSHOT_ONLY)

        proposal = self.propose(
            model_path=mp,
            tickers=tk,
            lookback_days=lb,
            cash=cash,
            signal=sid,
            portfolio_cfg=cfg,
            auto_leverage=auto_lev,
            leverage=fixed_lev,
        )
        executed = self.execute(
            orders=proposal.get("orders") or [],
            dry_run=do_dry,
            allow_real=do_real,
        )
        self.last_execute = executed
        self._cycle += 1
        out = {
            "ok": bool(proposal.get("ok")) and bool(executed.get("ok")),
            "cycle": self._cycle,
            "proposal": proposal,
            "execute": executed,
            "dry_run": do_dry,
            "allow_real": do_real,
        }
        return out

    def start(
        self,
        *,
        model_path: str | Path | None = None,
        tickers: list[str] | None = None,
        lookback_days: int = 400,
        interval_sec: int = 60,
        dry_run: bool = True,
        allow_real: bool = False,
        signal: str | None = None,
        auto_leverage: bool = False,
        leverage: float | None = None,
        portfolio_cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Фоновый цикл propose→execute. Real только при allow_real=True."""
        from traider.broker.bcs import BcsError, get_live_session

        if str(signal or "").strip().lower() in {"note", "note_torch", "rl_note"}:
            raise RuntimeError(_NOTE_SNAPSHOT_ONLY)
        sess = get_live_session()
        if not sess.connected:
            raise BcsError("сначала подключите BCS (virtual или real)")
        if sess.trading_mode == "real" and not dry_run and not allow_real:
            raise BcsError("реальный авто-режим: нужен allow_real=true")

        sid = "alpha"
        selected = self.tickers if tickers is None else tickers
        use_tickers = list(dict.fromkeys(t.strip().upper() for t in selected if t.strip()))
        if tickers is not None and len(use_tickers) < 2:
            raise RuntimeError("нужно ≥2 выбранных тикера для авто-режима")
        path = resolve_model_path(model_path or self.model_path)
        if len(use_tickers) < 2:
            bundle = _load_bundle(path)
            use_tickers = [str(t).upper() for t in (bundle.get("tickers") or [])]
        if len(use_tickers) < 2:
            raise RuntimeError("нужно ≥2 тикера для авто-режима")

        interval = max(15, int(interval_sec))
        with self._cfg_lock:
            self.signal = sid
            self.model_path = path
            self.tickers = use_tickers
            self.lookback_days = max(60, int(lookback_days))
            self.auto_interval_sec = interval
            self.auto_dry_run = bool(dry_run)
            self.auto_allow_real = bool(allow_real) and not bool(dry_run)
            self.auto_leverage = bool(auto_leverage)
            self.auto_portfolio_cfg = dict(portfolio_cfg or {})
            try:
                self.fixed_leverage = (
                    max(1.0, float(leverage)) if leverage is not None and float(leverage) >= 1 else None
                )
            except (TypeError, ValueError):
                self.fixed_leverage = None
            if self.auto_leverage:
                self.fixed_leverage = None
            self.last_error = None

        self._want_running = True
        alive = bool(self._thread and self._thread.is_alive())
        if alive:
            return {**self.status(), "note": "already running ∞ · config updated"}

        self._spawn_loop()
        return {**self.status(), "note": "running ∞ until stop"}

    def stop(self) -> dict[str, Any]:
        self._want_running = False
        self._stop.set()
        t = self._thread
        if t and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=5.0)
        self.running = False
        return {**self.status(), "note": "stopped"}

    def _resolve_tickers(
        self,
        tickers: list[str] | None,
        *,
        model_tickers: list[str] | None = None,
        series_ticker: str | None = None,
    ) -> list[str]:
        if tickers is not None:
            return list(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))
        use = [t.strip().upper() for t in (model_tickers or self.tickers or []) if t.strip()]
        series_t = (series_ticker or "").upper() or None
        if series_t and series_t not in use:
            use = [series_t, *use]
        if len(use) < 2:
            raw_u = read_json_object(resolve_state_path(LIQUID_UNIVERSE))
            if "tickers" in raw_u:
                use = [str(t).strip().upper() for t in (raw_u.get("tickers") or []) if str(t).strip()]
        if series_t and series_t not in use:
            use = [series_t, *use]
        return list(dict.fromkeys(use))

    def _load_feature_frames(
        self,
        use: list[str],
        *,
        lookback_days: int,
        panel_cap: int,
    ) -> dict[str, pd.DataFrame]:
        ddir = _data_dir()
        frames: dict[str, pd.DataFrame] = {}
        for t in use:
            try:
                df = build_or_load_ticker_features(
                    t,
                    ddir,
                    lookback_days=lookback_days,
                    max_lag=pd.Timedelta(minutes=20),
                )
            except Exception as e:
                log.warning("auto skip %s: %s", t, e)
                continue
            if len(df) < 50:
                continue
            frames[t] = df.tail(min(len(df), panel_cap)).copy()
        return frames

    def _load_ohlcv_frames(
        self,
        use: list[str],
        *,
        lookback_days: int,
        panel_cap: int = 12000,
    ) -> dict[str, pd.DataFrame]:
        """Read the selected NoteTorch 10-minute inputs with exchange timestamps."""
        from traider.signals.note_torch import normalize_ohlcv_frame

        ddir = _data_dir()
        frames: dict[str, pd.DataFrame] = {}
        problems: list[str] = []
        start = pd.Timestamp.now(tz="Europe/Moscow") - pd.Timedelta(days=int(lookback_days))
        for t in use:
            paths = (
                ddir / f"{t}_10m.parquet", ddir / "parquet" / f"{t}_10m.parquet",
                ddir / "moex_universe_backup" / "parquet" / f"{t}_10m.parquet",
            )
            path = next((candidate for candidate in paths if candidate.is_file()), None)
            if path is None:
                problems.append(f"{t}: нет 10-минутных свечей")
                continue
            try:
                df = normalize_ohlcv_frame(pd.read_parquet(path), t)
                frame = df.loc[df.index >= start].tail(panel_cap)
                if frame.empty:
                    problems.append(f"{t}: нет свечей в заданном периоде")
                else:
                    frames[t] = frame
            except Exception as e:
                log.warning("note_torch read %s: %s", t, e)
                problems.append(f"{t}: не удалось прочитать 10-минутные свечи")
        if problems:
            raise RuntimeError("note_torch: " + "; ".join(problems))
        return frames

    def score(
        self,
        *,
        model_path: str | Path | None = None,
        tickers: list[str] | None = None,
        lookback_days: int = 400,
        series_ticker: str | None = None,
        series_limit: int = 800,
        signal: str | None = None,
    ) -> dict[str, Any]:
        """Считает score на последнем баре (alpha joblib или note_torch)."""
        raw_sid = (signal or "alpha").strip().lower()
        sid = "note_torch" if raw_sid in {"note", "note_torch", "rl_note"} else "alpha"
        series_t = (series_ticker or "").upper() or None
        panel_cap = 5000
        if series_t:
            panel_cap = max(5000, min(int(series_limit), 12000))

        if sid == "note_torch":
            from traider.signals.note_torch import (
                checkpoint_tickers, load_checkpoint, resolve_checkpoint, score_ohlcv_panel,
            )

            ckpt = resolve_checkpoint(model_path)
            blob = load_checkpoint(ckpt)
            use = checkpoint_tickers(blob)
            if tickers is not None:
                requested = [t.strip().upper() for t in tickers]
                if len(requested) != len(use) or set(requested) != set(use):
                    raise ValueError(f"note_torch: для этого checkpoint выберите {', '.join(use)}")
            if series_t and series_t not in use:
                raise ValueError(f"note_torch: {series_t} отсутствует в checkpoint")
            frames = self._load_ohlcv_frames(use, lookback_days=max(lookback_days, 200), panel_cap=12000)
            now = pd.Timestamp.now(tz="UTC")
            tickers_ok, scores, meta = score_ohlcv_panel(frames, ckpt=ckpt, checkpoint=blob, as_of=now)
            rows = [
                {"ticker": t, "score": float(score), "atr_pct": meta["atr_pct"][t],
                 "close": meta["prices"][t], "time": meta["time"]}
                for t, score in zip(tickers_ok, scores, strict=True)
            ]
            return {
                "ok": True,
                "signal": sid,
                "model": str(ckpt),
                "model_path": str(ckpt),
                "scored_at": now.timestamp(),
                "n": len(rows),
                "rows": rows,
                "series": [],
                "meta": meta,
            }

        # --- alpha joblib ---
        path = resolve_model_path(model_path)
        bundle = _load_bundle(path)
        feat_cols = list(bundle.get("feat_cols") or [])
        if not feat_cols:
            raise RuntimeError("в бандле нет feat_cols")

        model_tickers = list(bundle.get("tickers") or [])
        use = self._resolve_tickers(tickers, model_tickers=model_tickers, series_ticker=series_ticker)
        if len(use) < 2:
            raise RuntimeError("нужно ≥2 тикера для кросс-секции")

        frames = self._load_feature_frames(use, lookback_days=lookback_days, panel_cap=panel_cap)
        if tickers is not None:
            missing = [t for t in use if t not in frames]
            if missing:
                raise RuntimeError(f"нет признаков для выбранных тикеров: {', '.join(missing)}")
        if len(frames) < 2:
            raise RuntimeError("мало тикеров с фичами (≥2)")

        chunks = []
        for t, part in frames.items():
            p = part.copy()
            p["ticker"] = t
            chunks.append(p)
        panel = pd.concat(chunks, axis=0).sort_index()
        panel = add_cross_sectional_ranks(panel)
        missing = [c for c in feat_cols if c not in panel.columns]
        if missing:
            raise RuntimeError(f"нет фич: {missing[:8]}")

        X = panel[feat_cols].to_numpy(np.float32)
        scores_all = _predict_bundle(bundle, X)
        panel = panel.copy()
        panel["score"] = scores_all

        rows = []
        for t, g in panel.groupby("ticker", sort=False):
            last = g.iloc[-1]
            atr = float(last["atr_n"]) if "atr_n" in g.columns else 0.01
            if not np.isfinite(atr) or atr <= 0:
                atr = 0.01
            ts = last.name
            rows.append(
                {
                    "ticker": str(t).upper(),
                    "score": float(last["score"]),
                    "atr_pct": atr,
                    "close": float(last["close"]) if "close" in g.columns else None,
                    "time": int(pd.Timestamp(ts).timestamp())
                    if hasattr(ts, "timestamp") or isinstance(ts, (pd.Timestamp,))
                    else None,
                }
            )

        series = []
        if series_t:
            g = panel.loc[panel["ticker"] == series_t]
            if len(g):
                lim = max(50, min(int(series_limit), 12000))
                tail = g.tail(lim)
                for ts, row in tail.iterrows():
                    try:
                        t_unix = int(pd.Timestamp(ts).timestamp())
                    except Exception:
                        continue
                    sc = float(row["score"])
                    if not np.isfinite(sc):
                        continue
                    series.append(
                        {
                            "time": t_unix,
                            "score": sc,
                            "close": float(row["close"])
                            if "close" in row and np.isfinite(row["close"])
                            else None,
                        }
                    )

        self.signal = "alpha"
        self.model_path = path
        self.tickers = [r["ticker"] for r in rows]
        self.last_scores = {r["ticker"]: r["score"] for r in rows}
        self.last_run_at = time.time()
        self.last_error = None
        out = {
            "ok": True,
            "signal": "alpha",
            "model_path": str(path),
            "n": len(rows),
            "rows": rows,
            "scored_at": self.last_run_at,
        }
        if series_t:
            out["series_ticker"] = series_t
            out["series"] = series
        return out

    def propose(
        self,
        *,
        model_path: str | Path | None = None,
        tickers: list[str] | None = None,
        lookback_days: int = 400,
        cash: float | None = None,
        prices: dict[str, float] | None = None,
        lots: dict[str, int] | None = None,
        portfolio_cfg: dict[str, Any] | None = None,
        signal: str | None = None,
        auto_leverage: bool | None = None,
        leverage: float | None = None,
    ) -> dict[str, Any]:
        """Score → PortfolioEngine weights → целевые лоты / дельты."""
        cfg = _merge_signal_portfolio(signal, portfolio_cfg)
        sid = str(cfg.get("signal") or signal or self.signal or "alpha")
        note_snapshot = sid == "note_torch"
        if note_snapshot:
            self.last_proposal = None
        scored = self.score(
            model_path=model_path,
            tickers=tickers,
            lookback_days=lookback_days,
            signal=sid,
        )
        rows = scored["rows"]
        tickers_u = [r["ticker"] for r in rows]
        signals = np.asarray([r["score"] for r in rows], dtype=np.float64)
        proba = (signals + 1.0) / 2.0 if note_snapshot else signals
        atr = np.asarray([r["atr_pct"] for r in rows], dtype=np.float64)

        use_auto_lev = self.auto_leverage if auto_leverage is None else bool(auto_leverage)
        force_lev = leverage if leverage is not None else self.fixed_leverage
        lev_info: dict[str, Any] | None = None
        margin_snap: dict[str, Any] | None = None
        prefs_lev: float | None = None
        try:
            from traider.api.routers.prefs import load_prefs

            prefs_lev = float(load_prefs().get("default_leverage") or 1.0)
        except Exception:
            prefs_lev = None
        try:
            from traider.broker.bcs import get_live_session

            sess0 = get_live_session()
            if sess0.connected:
                margin_snap = sess0.margin_snapshot(tickers=tickers_u, network=False)
        except Exception:
            margin_snap = None

        if use_auto_lev:
            from traider.live.auto_leverage import pick_auto_leverage

            lev_info = pick_auto_leverage(
                proba,
                max_leverage=5.0,
                margin=margin_snap,
                prefs_default=prefs_lev,
            )
            cfg["leverage"] = float(lev_info["leverage"])
        elif force_lev is not None:
            try:
                cfg["leverage"] = max(1.0, float(force_lev))
                lev_info = {"leverage": cfg["leverage"], "reason": "fixed", "cap": 5.0}
            except (TypeError, ValueError):
                pass

        eng = _engine_from_cfg(cfg)
        self.last_leverage_info = {
            **(lev_info or {"leverage": float(eng.leverage), "reason": "config"}),
            "auto": use_auto_lev,
        }
        disc = discounts_array(
            tickers_u,
            cfg.get("discounts") if isinstance(cfg.get("discounts"), dict) else None,
            default=float(cfg.get("default_discount") or 1.0),
        )
        try:
            bar_hour = int(pd.Timestamp.now(tz="Europe/Moscow").hour)
        except Exception:
            bar_hour = int(pd.Timestamp.utcnow().hour)
        w = eng.weights_from_scores(
            proba,
            atr,
            breadth_pos=float(np.mean(proba > 0.5)),
            median_short=float(np.median(proba) - 0.5),
            max_rvol=1.0,
            mean_htf=1.0,
            mean_adx=0.25,
            discounts=disc,
            bar_hour=bar_hour,
        )
        if note_snapshot:
            w = np.where(w * signals > 0.0, w, 0.0)
        weights = {t: float(w[i]) for i, t in enumerate(tickers_u)}
        self.last_weights = weights

        # капитал / цены / лоты из BCS если есть
        from traider.broker.bcs import BcsError, get_live_session

        sess = get_live_session()
        px = dict(prices or {})
        lot_map = dict(lots or {})
        cash_v = cash
        equity: float | None = None
        positions: dict[str, float] = {}
        cash_source = "param" if cash_v is not None else "default"

        if sess.connected:
            try:
                pf = sess.refresh_portfolio(force=True)
                if cash_v is None:
                    cash_v = float(
                        pf.get("cash_free_rub")
                        if pf.get("cash_free_rub") is not None
                        else (
                            pf.get("cash")
                            if pf.get("cash") is not None
                            else pf.get("buying_power") or 0
                        )
                    )
                    cash_source = f"session:{sess.trading_mode}"
                eq_raw = pf.get("equity_rub")
                if eq_raw is None:
                    eq_raw = pf.get("equity")
                if eq_raw is not None:
                    equity = float(eq_raw)
                for p in pf.get("positions") or []:
                    t = str(p.get("ticker") or "").upper()
                    if t:
                        positions[t] = float(p.get("quantity") or 0)
                live_px = sess._last_prices()
                for t, v in live_px.items():
                    px.setdefault(t, float(v))
                try:
                    meta = sess.refresh_instruments(tickers_u, force=False)
                    for t, m in meta.items():
                        lot_map.setdefault(t, int(m.get("lot") or 1))
                except Exception:
                    pass
            except Exception as e:
                log.warning("auto portfolio: %s", e)
                if cash_v is None:
                    raise BcsError(
                        f"не удалось прочитать кэш сессии BCS: {e}"
                    ) from e

        if cash_v is None:
            cash_v = 1_000_000.0
            cash_source = "default"

        # цены из scored close
        for r in rows:
            t = r["ticker"]
            if t not in px and r.get("close"):
                px[t] = float(r["close"])

        # MOEX lots fallback
        try:
            from traider.data.moex import fetch_tqbr_board_ref

            for row in fetch_tqbr_board_ref():
                t = str(row["ticker"]).upper()
                if t in tickers_u:
                    lot_map.setdefault(t, max(1, int(row.get("lot") or 1)))
                    if t not in px and row.get("last"):
                        px[t] = float(row["last"])
        except Exception:
            pass

        # equity: из портфеля BCS, иначе cash + mark позиций
        if equity is None:
            pos_val = 0.0
            for t, q in positions.items():
                if t in px:
                    pos_val += float(q) * float(px[t])
            equity = float(cash_v) + pos_val

        orders: list[dict[str, Any]] = []
        targets: list[dict[str, Any]] = []
        for i, t in enumerate(tickers_u):
            wt = float(w[i])
            price = float(px.get(t) or 0)
            lot = max(1, int(lot_map.get(t) or 1))
            if price <= 0:
                targets.append(
                    {
                        "ticker": t,
                        "weight": round(wt, 6),
                        "score": float(signals[i]),
                        "error": "no_price",
                    }
                )
                continue
            target_value = wt * equity
            target_shares = target_value / price
            # округление к лотам (знак сохраняем)
            target_lots = int(np.sign(target_shares) * np.floor(abs(target_shares) / lot))
            target_sh = target_lots * lot
            have = float(positions.get(t) or 0)
            have_lots = int(np.sign(have) * np.floor(abs(have) / lot)) if lot else 0
            delta_lots = int(target_lots - have_lots)
            lot_cost = price * lot
            row_t = {
                "ticker": t,
                "weight": round(wt, 6),
                "score": round(float(signals[i]), 6),
                "price": round(price, 6),
                "lot": lot,
                "lot_cost": round(lot_cost, 2),
                "target_lots": target_lots,
                "target_shares": target_sh,
                "have_shares": have,
                "delta_lots": delta_lots,
                "notional": round(abs(delta_lots) * lot_cost, 2),
            }
            targets.append(row_t)
            if delta_lots == 0 or note_snapshot:
                continue
            side = "buy" if delta_lots > 0 else "sell"
            # не покупаем, если маржа 1 лота не влезает в кэш (с учётом плеча)
            lev_ord = max(1.0, float(eng.leverage) or 1.0)
            margin_need = lot_cost / lev_ord
            if side == "buy" and margin_need > float(cash_v) + 1e-9:
                row_t["skipped"] = "margin > cash"
                continue
            orders.append(
                {
                    "ticker": t,
                    "side": side,
                    "quantity": abs(delta_lots),  # лоты для BCS
                    "order_type": "market",
                    "score": row_t["score"],
                    "weight": row_t["weight"],
                    "lot": lot,
                    "shares": abs(delta_lots) * lot,
                    "est_cost": round(abs(delta_lots) * lot_cost, 2),
                    "leverage": lev_ord if side == "buy" and lev_ord > 1.0 else None,
                }
            )

        proposal = {
            "ok": True,
            "equity": round(float(equity), 2),
            "cash": round(float(cash_v), 2),
            "cash_source": cash_source,
            "trading_mode": sess.trading_mode if sess.connected else "offline",
            "connected": bool(sess.connected),
            "model_path": scored.get("model_path"),
            "signal": sid,
            "engine": {
                "margin_mode": eng.margin_mode,
                "leverage": eng.leverage,
                "weight_mode": eng.weight_mode,
                "topk_long": eng.topk_long,
                "topk_short": eng.topk_short,
                "rebalance_every": eng.rebalance_every,
                "use_meta_size": eng.use_meta_size,
                "equal_weight": eng.equal_weight,
                "signal": sid,
            },
            "leverage_info": self.last_leverage_info,
            "weights": weights,
            "targets": targets,
            "orders": orders,
            "n_orders": len(orders),
            "scored_at": scored["scored_at"],
            "note": "quantity в orders — лоты BCS. Плечо влияет на маржу virtual и gross весов.",
        }
        if note_snapshot:
            proposal["score_meta"] = scored["meta"]
            proposal["execution_supported"] = False
            proposal["note"] = _NOTE_SNAPSHOT_ONLY
            self.last_scores = dict(zip(tickers_u, signals.tolist(), strict=True))
            self.last_run_at = scored["scored_at"]
        else:
            self._write_live_trace(proposal, tickers_u, weights)
        self.last_proposal = proposal
        return proposal

    def _write_live_trace(
        self,
        proposal: dict[str, Any],
        tickers: list[str],
        weights: dict[str, float],
    ) -> None:
        """Снимок для paper-trace / offline positions на Live."""
        try:
            path = _checkpoint_dir() / "live_trace.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            w_final = [float(weights.get(t, 0.0)) for t in tickers]
            payload = {
                "source": "auto_live",
                "model_path": proposal.get("model_path"),
                "scored_at": proposal.get("scored_at"),
                "equity": proposal.get("equity"),
                "cash": proposal.get("cash"),
                "tickers": tickers,
                "weights_final": w_final,
                "weights": [dict(zip(tickers, w_final))],
                "scores": self.last_scores,
                "orders": proposal.get("orders") or [],
                "n_orders": proposal.get("n_orders"),
                "engine": proposal.get("engine"),
            }
            path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except Exception as e:
            log.warning("live_trace write: %s", e)

    def execute(
        self,
        *,
        orders: list[dict[str, Any]] | None = None,
        dry_run: bool = True,
        allow_real: bool = False,
    ) -> dict[str, Any]:
        """Исполняет proposal через BCS session."""
        from traider.broker.bcs import BcsError, get_live_session

        sess = get_live_session()
        if not sess.connected:
            raise BcsError("Live BCS не подключён — откройте Live и Подключить")
        if sess.trading_mode == "real" and not allow_real:
            raise BcsError("реальный режим: передайте allow_real=true для исполнения")
        if sess.trading_mode == "offline":
            raise BcsError("режим offline")

        plan = orders if orders is not None else (self.last_proposal or {}).get("orders") or []
        if not plan:
            return {"ok": True, "dry_run": dry_run, "executed": [], "detail": "нет ордеров"}

        executed: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        gated: list[dict[str, Any]] = []
        for o in plan:
            ticker = str(o.get("ticker") or "").upper()
            side = str(o.get("side") or "").lower()
            qty = int(o.get("quantity") or 0)
            if not ticker or qty < 1 or side not in ("buy", "sell"):
                continue
            entry = {
                "ticker": ticker,
                "side": side,
                "quantity": qty,
                "order_type": o.get("order_type") or "market",
            }
            if dry_run:
                entry["status"] = "dry_run"
                executed.append(entry)
                continue
            try:
                lev_o = o.get("leverage")
                if lev_o is None and self.last_proposal:
                    eng_meta = (self.last_proposal.get("engine") or {}) if isinstance(self.last_proposal, dict) else {}
                    lev_o = eng_meta.get("leverage")
                try:
                    lev_f = float(lev_o) if lev_o is not None else None
                except (TypeError, ValueError):
                    lev_f = None
                res = sess.place_order(
                    ticker=ticker,
                    side=side,
                    quantity=qty,
                    order_type=str(o.get("order_type") or "market"),
                    leverage=lev_f if side == "buy" and lev_f and lev_f > 1.0 else None,
                )
                entry["status"] = "ok"
                entry["leverage"] = lev_f
                entry["result"] = res
                executed.append(entry)
            except Exception as e:
                errors.append({"ticker": ticker, "error": str(e)})

        out = {
            "ok": not errors,
            "dry_run": dry_run,
            "trading_mode": sess.trading_mode,
            "executed": executed,
            "gated": gated,
            "errors": errors,
            "n": len(executed),
        }
        if self.last_proposal is not None:
            self.last_proposal = {**self.last_proposal, "last_execute": out}
        return out


def get_auto_engine() -> AutoLiveEngine:
    global _ENGINE
    with _lock:
        if _ENGINE is None:
            _ENGINE = AutoLiveEngine()
        return _ENGINE
