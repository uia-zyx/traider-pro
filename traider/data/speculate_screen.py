"""Pick speculative MOEX names: TQBR board API filter → 1h/1d OHLC score."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from traider.data.runtime_state import LIQUID_UNIVERSE, SPECULATE_UNIVERSE, state_path, write_json_atomic

BarInterval = Literal["1h", "1d"]


def _data_roots(data_dir: str | Path) -> list[Path]:
    root = Path(data_dir)
    return [p for p in (root / "moex_universe_backup", root / "parquet", root / "cache", root) if p.exists()]


_INTERVAL_SUFFIXES = ("_10M", "_1H", "_1D", "_60M", "_24M", "_10", "_60", "_24")


def _load_ohlcv(path: Path, interval: BarInterval, *, max_rows: int = 4_000) -> pd.DataFrame | None:
    try:
        df = pd.read_parquet(path)
    except Exception:
        return None
    if df is None or df.empty:
        return None
    cols = {c.lower(): c for c in df.columns}
    if "close" not in cols or "volume" not in cols:
        return None
    use = [cols["close"], cols["volume"]]
    for opt in ("high", "low", "open"):
        if opt in cols:
            use.append(cols[opt])
    out = df[use].copy()
    rename = {cols["close"]: "close", cols["volume"]: "volume"}
    for opt in ("high", "low", "open"):
        if opt in cols:
            rename[cols[opt]] = opt
    out = out.rename(columns=rename).dropna(subset=["close", "volume"])
    if path.stem.upper().endswith(("_10M", "_10")):
        from traider.data.resample import resample_ohlcv

        if "begin" in df:
            out["begin"] = pd.to_datetime(df.loc[out.index, "begin"])
        elif isinstance(out.index, pd.DatetimeIndex):
            out["begin"] = out.index
        else:
            return None
        if not {"open", "high", "low"} <= set(out.columns):
            return None
        out = resample_ohlcv(out, 60 if interval == "1h" else 24)
    if len(out) > max_rows:
        out = out.iloc[-max_rows:]
    return out


def _local_tickers(data_dir: str | Path) -> list[str]:
    return sorted({
        path.stem.rsplit("_", 1)[0].upper()
        for root in _data_roots(data_dir)
        for path in root.glob("**/*.parquet")
        if path.stem.upper().endswith(_INTERVAL_SUFFIXES)
    })


def _find_local_bar(data_dir: str | Path, ticker: str, interval: BarInterval) -> Path | None:
    t = ticker.upper()
    want = ("_1H", "_60M", "_60") if interval == "1h" else ("_1D", "_24M", "_24")
    fallback = ("_10M", "_10")
    hits: list[tuple[int, Path]] = []
    for root in _data_roots(data_dir):
        for path in root.glob(f"**/{t}_*.parquet"):
            stem = path.stem.upper()
            if not stem.startswith(t + "_"):
                continue
            suf = stem[len(t) :]
            if suf in want:
                hits.append((0, path))
            elif suf in fallback:
                hits.append((1, path))
    hits.sort(key=lambda x: x[0])
    return hits[0][1] if hits else None


def _fetch_remote_bars(ticker: str, interval: BarInterval, *, lookback_days: int = 400) -> pd.DataFrame | None:
    try:
        from traider.data.moex import fetch_candles
    except Exception:
        return None
    moex_iv = 60 if interval == "1h" else 24
    till = datetime.now(timezone.utc).date()
    fr = till - timedelta(days=max(60, int(lookback_days)))
    try:
        df = fetch_candles(ticker, moex_iv, fr.isoformat(), till.isoformat())
    except Exception:
        return None
    if df is None or df.empty:
        return None
    cols = {c.lower(): c for c in df.columns}
    if "close" not in cols:
        return None
    out = pd.DataFrame(
        {
            "close": df[cols["close"]].astype(float),
            "volume": df[cols["volume"]].astype(float) if "volume" in cols else 0.0,
        }
    )
    for opt in ("high", "low", "open"):
        if opt in cols:
            out[opt] = df[cols[opt]].astype(float)
    return out.dropna(subset=["close"])


def _score_frame(df: pd.DataFrame, *, min_bars: int = 80) -> dict[str, float] | None:
    close = pd.to_numeric(df["close"], errors="coerce")
    vol = pd.to_numeric(df["volume"], errors="coerce")
    valid = np.isfinite(close) & (close > 0) & np.isfinite(vol) & (vol >= 0)
    df = df.loc[valid]
    close = close.loc[valid]
    vol = vol.loc[valid]
    if len(close) < max(40, min_bars):
        return None
    ret = close.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    if len(ret) < 39:
        return None

    med_vol = float(vol.median()) if len(vol) else 0.0
    liq = float(np.clip(math.log1p(max(0.0, med_vol)) / math.log1p(2_000_000.0), 0.0, 1.5))
    # fewer bars/day on 1h/1d → softer annualization
    rv = float(ret.tail(120).std() * math.sqrt(max(20, len(ret.tail(250)))))
    vol_s = float(np.clip(rv / 0.45, 0.0, 1.8))

    n = len(close)
    mom_fast = float(abs(close.iloc[-1] / close.iloc[-min(10, n)] - 1.0))
    mom_slow = float(abs(close.iloc[-1] / close.iloc[-min(40, n)] - 1.0))
    mom_s = float(np.clip(0.55 * (mom_fast / 0.05) + 0.45 * (mom_slow / 0.12), 0.0, 1.8))

    if "high" in df.columns and "low" in df.columns:
        rng = ((df["high"].astype(float) - df["low"].astype(float)) / close)
        rng = rng[np.isfinite(rng) & (rng >= 0)]
        if len(rng) > 40:
            recent = float(rng.tail(12).median())
            base = float(rng.tail(80).median()) or 1e-6
            expand = recent / base
        else:
            expand = 1.0
    else:
        expand = 1.0
    expand_s = float(np.clip(expand / 1.3, 0.0, 1.6))

    v_tail = float(vol.tail(20).mean()) if len(vol) else 0.0
    v_base = float(vol.tail(120).mean()) or 1.0
    act_s = float(np.clip(((v_tail / v_base) - 0.7) / 1.0, 0.0, 1.5))

    score = 0.30 * vol_s + 0.28 * mom_s + 0.18 * expand_s + 0.16 * liq + 0.08 * act_s
    if rv < 0.05:
        score *= 0.6
    return {
        "score": float(score),
        "median_volume": med_vol,
        "bars": float(len(df)),
        "rv": rv,
        "mom5": mom_fast,
        "mom20": mom_slow,
        "liq": liq,
        "expand": expand,
        "activity": v_tail / v_base if v_base else 1.0,
    }


def _board_prefilter(
    board: list[dict[str, Any]],
    *,
    top_n: int,
    min_valtoday: float,
    min_price: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in board:
        t = str(row.get("ticker") or "").upper()
        if not t or not t.isalpha() or len(t) > 12:
            continue
        last = row.get("last")
        if last is None:
            last = row.get("prev")
        try:
            px = float(last) if last is not None else 0.0
        except (TypeError, ValueError):
            px = 0.0
        if not math.isfinite(px) or px < min_price:
            continue
        try:
            val = float(row.get("valtoday") or 0.0)
        except (TypeError, ValueError):
            val = 0.0
        if not math.isfinite(val) or val < min_valtoday:
            continue
        try:
            chg = abs(float(row.get("chg_pct") or 0.0))
        except (TypeError, ValueError):
            chg = 0.0
        if not math.isfinite(chg):
            chg = 0.0
        # LASTTOPREVPRICE on MOEX is usually % change
        chg_s = float(np.clip(chg / 4.0, 0.0, 1.8))
        liq_s = float(np.clip(math.log1p(val) / math.log1p(5e9), 0.0, 1.6))
        hi = row.get("high")
        lo = row.get("low")
        try:
            if hi is not None and lo is not None and px > 0:
                day_rng = (float(hi) - float(lo)) / px
            else:
                day_rng = 0.0
        except (TypeError, ValueError):
            day_rng = 0.0
        if not math.isfinite(day_rng):
            day_rng = 0.0
        rng_s = float(np.clip(day_rng / 0.04, 0.0, 1.8))
        board_score = 0.40 * liq_s + 0.35 * chg_s + 0.25 * rng_s
        rows.append(
            {
                "ticker": t,
                "name": row.get("name") or t,
                "last": px,
                "valtoday": val,
                "chg_pct": chg,
                "day_range": day_rng,
                "board_score": float(board_score),
                "lot": int(row.get("lot") or 1),
            }
        )
    rows.sort(key=lambda r: float(r["board_score"]), reverse=True)
    return rows[: max(top_n * 4, top_n)]


def screen_speculate(
    data_dir: str | Path,
    *,
    top_n: int = 15,
    min_median_volume: float = 0.0,  # kept for CLI compat; board uses min_valtoday
    min_bars: int = 80,
    max_scan: int = 400,
    interval: BarInterval = "1h",
    min_valtoday: float = 5_000_000.0,
    min_price: float = 1.0,
    force_board: bool = False,
    fetch_remote: bool = True,
) -> list[dict[str, Any]]:
    """1) Filter TQBR via MOEX ISS API  2) Score survivors on 1h/1d OHLC."""
    from traider.data.moex import fetch_tqbr_board_ref

    board = []
    if fetch_remote or force_board:
        try:
            board = fetch_tqbr_board_ref(force=bool(force_board))
        except (OSError, RuntimeError, ValueError):
            if force_board or not _local_tickers(data_dir):
                raise
    pre = _board_prefilter(
        board,
        top_n=min(int(top_n), 40),
        min_valtoday=float(min_valtoday),
        min_price=float(min_price),
    )
    if not pre and board:
        # A stale board cache may lack VALTODAY.
        pre = _board_prefilter(board, top_n=min(int(top_n), 40), min_valtoday=0.0, min_price=min_price)
    offline = not board
    if offline:
        pre = [{"ticker": ticker, "board_score": None} for ticker in _local_tickers(data_dir)]

    ranked: list[dict[str, Any]] = []
    for i, brow in enumerate(pre):
        if i >= max_scan:
            break
        t = str(brow["ticker"])
        path = _find_local_bar(data_dir, t, interval)
        df = _load_ohlcv(path, interval) if path else None
        source = "local"
        if df is None and fetch_remote and not offline:
            df = _fetch_remote_bars(t, interval)
            source = "moex_api"
        metrics = _score_frame(df, min_bars=min_bars) if df is not None else None
        if metrics and metrics["median_volume"] < min_median_volume:
            continue
        if offline and (not metrics or float(df["close"].iloc[-1]) < min_price):
            continue
        bar_score = float(metrics["score"]) if metrics else 0.0
        board_score = brow["board_score"]
        if offline:
            final = bar_score
        else:
            final = 0.45 * float(board_score) + 0.55 * bar_score if metrics else float(board_score) * 0.7
        ranked.append(
            {
                "ticker": t,
                "name": brow.get("name") or t,
                "score": round(final, 4),
                "board_score": round(float(board_score), 4) if board_score is not None else None,
                "bar_score": round(bar_score, 4) if metrics else None,
                "median_volume": round(float(metrics["median_volume"]), 1) if metrics else None,
                "bars": int(metrics["bars"]) if metrics else None,
                "rv": round(float(metrics["rv"]), 4) if metrics else None,
                "mom5": round(float(metrics["mom5"]), 4) if metrics else None,
                "mom20": round(float(metrics["mom20"]), 4) if metrics else None,
                "valtoday": brow.get("valtoday"),
                "chg_pct": brow.get("chg_pct"),
                "last": brow.get("last"),
                "day_range": round(float(brow.get("day_range") or 0.0), 4),
                "interval": interval,
                "bar_source": source if metrics else None,
                "style": "speculative",
                "path": str(path) if path else None,
            }
        )
    ranked.sort(key=lambda r: float(r["score"]), reverse=True)
    # Prefer names that actually got bar metrics when available
    with_bars = [r for r in ranked if r.get("bar_score") is not None]
    pool = with_bars if len(with_bars) >= max(3, top_n // 2) else ranked
    return pool[: max(1, int(top_n))]


def build_and_save_speculate(
    data_dir: str | Path,
    out_json: str | Path | None = None,
    *,
    also_liquid: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    rows = screen_speculate(data_dir, **kwargs)
    if not rows:
        raise ValueError("Нет инструментов с подходящими данными для скрининга")
    tickers = [str(r["ticker"]).upper() for r in rows]
    payload = {
        "tickers": tickers,
        "n": len(tickers),
        "styles": {t: "speculative" for t in tickers},
        "screen": rows,
        "kind": "speculate",
        "params": {
            "top_n": kwargs.get("top_n", 15),
            "interval": kwargs.get("interval", "1h"),
            "min_valtoday": kwargs.get("min_valtoday", 5_000_000.0),
            "min_bars": kwargs.get("min_bars", 80),
            "force_board": kwargs.get("force_board", False),
        },
    }
    root = Path(data_dir)
    out = Path(out_json) if out_json is not None else state_path(SPECULATE_UNIVERSE, data_dir=root)
    write_json_atomic(out, payload)
    if also_liquid:
        write_json_atomic(
            state_path(LIQUID_UNIVERSE, data_dir=root),
            {**payload, "source": "speculate_screen"},
        )
    payload["out"] = str(out)
    return payload
