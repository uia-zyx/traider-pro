from __future__ import annotations

import json
import os
import time
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from requests.exceptions import SSLError

ISS_CANDLES = (
    "https://iss.moex.com/iss/engines/stock/markets/shares/"
    "securities/{security}/candles.json"
)
ISS_TQBR_SECURITIES = (
    "https://iss.moex.com/iss/engines/stock/markets/shares/"
    "boards/TQBR/securities.json"
)
NATIVE = (1, 10, 60, 24, 7, 31, 4)

# TQBR board cache: memory (fresh) + disk (cold start)
_MEM_TTL_SEC = 600.0
_DISK_TTL_SEC = 86_400.0
_TQBR_CACHE: dict[str, object] = {"at": 0.0, "rows": []}
_MOEX_VERIFY: bool | None = None  # None = try verify, fallback on SSLError


def _moex_verify_pref() -> bool | None:
    """MOEX_SSL_VERIFY=0/false → never verify; =1/true → always verify; unset → auto."""
    raw = os.environ.get("MOEX_SSL_VERIFY", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    return None


def _moex_get(sess: requests.Session, url: str, *, params: dict, timeout: int) -> requests.Response:
    """GET with optional SSL verify fallback (corporate MITM / self-signed chain)."""
    global _MOEX_VERIFY
    pref = _moex_verify_pref()
    verify = pref if pref is not None else (True if _MOEX_VERIFY is None else _MOEX_VERIFY)
    try:
        r = sess.get(url, params=params, timeout=timeout, verify=verify)
        if pref is None:
            _MOEX_VERIFY = verify
        return r
    except SSLError:
        if verify is False:
            raise
        warnings.warn(
            "MOEX SSL verify failed; retrying with verify=False "
            "(set MOEX_SSL_VERIFY=0 to silence, =1 to forbid)",
            RuntimeWarning,
            stacklevel=2,
        )
        if pref is None:
            _MOEX_VERIFY = False
        return sess.get(url, params=params, timeout=timeout, verify=False)


def _tqbr_disk_path() -> Path:
    return Path(os.environ.get("DATA_DIR") or "data") / "cache" / "tqbr_board.json"


def _load_tqbr_disk(*, max_age: float) -> list[dict] | None:
    path = _tqbr_disk_path()
    if not path.exists():
        return None
    try:
        if time.time() - path.stat().st_mtime > max_age:
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        rows = raw.get("rows") if isinstance(raw, dict) else raw
        if isinstance(rows, list) and rows:
            return rows
    except Exception:
        return None
    return None


def _save_tqbr_disk(rows: list[dict]) -> None:
    path = _tqbr_disk_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"at": time.time(), "n": len(rows), "rows": rows}, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
    except Exception:
        pass


def _fetch_tqbr_board_network() -> list[dict]:
    by_ticker: dict[str, dict] = {}
    start = 0
    with requests.Session() as sess:
        while True:
            r = _moex_get(
                sess,
                ISS_TQBR_SECURITIES,
                params={
                    "iss.meta": "off",
                    "iss.only": "securities,marketdata",
                    "securities.columns": "SECID,LOTSIZE,PREVPRICE,SECNAME,SHORTNAME",
                    "marketdata.columns": (
                        "SECID,LAST,LCURRENTPRICE,VALTODAY,VOLTODAY,NUMTRADES,"
                        "LASTTOPREVPRICE,HIGH,LOW,OPEN"
                    ),
                    "start": start,
                },
                timeout=20,
            )
            r.raise_for_status()
            payload = r.json()
            sec_block = payload.get("securities") or {}
            md_block = payload.get("marketdata") or {}
            sec_cols = sec_block.get("columns") or []
            md_cols = md_block.get("columns") or []
            sec_data = sec_block.get("data") or []
            md_data = md_block.get("data") or []
            if not sec_data and not md_data:
                break
            page_n = 0
            for row in sec_data:
                item = dict(zip(sec_cols, row))
                t = str(item.get("SECID") or "").upper()
                if not t:
                    continue
                lot = item.get("LOTSIZE")
                try:
                    lot_i = max(1, int(lot))
                except (TypeError, ValueError):
                    lot_i = 1
                prev = item.get("PREVPRICE")
                try:
                    prev_f = float(prev) if prev is not None else None
                except (TypeError, ValueError):
                    prev_f = None
                name = str(item.get("SECNAME") or item.get("SHORTNAME") or t)
                by_ticker[t] = {
                    "ticker": t,
                    "lot": lot_i,
                    "name": name,
                    "prev": prev_f,
                    "last": None,
                    "valtoday": None,
                    "voltoday": None,
                    "numtrades": None,
                    "chg_pct": None,
                    "high": None,
                    "low": None,
                    "open": None,
                }
                page_n += 1
            for row in md_data:
                item = dict(zip(md_cols, row))
                t = str(item.get("SECID") or "").upper()
                if t not in by_ticker:
                    continue
                last = item.get("LAST")
                if last is None:
                    last = item.get("LCURRENTPRICE")
                try:
                    last_f = float(last) if last is not None else None
                except (TypeError, ValueError):
                    last_f = None
                by_ticker[t]["last"] = last_f

                def _f(key: str) -> float | None:
                    v = item.get(key)
                    try:
                        return float(v) if v is not None else None
                    except (TypeError, ValueError):
                        return None

                by_ticker[t]["valtoday"] = _f("VALTODAY")
                by_ticker[t]["voltoday"] = _f("VOLTODAY")
                nt = item.get("NUMTRADES")
                try:
                    by_ticker[t]["numtrades"] = int(nt) if nt is not None else None
                except (TypeError, ValueError):
                    by_ticker[t]["numtrades"] = None
                by_ticker[t]["chg_pct"] = _f("LASTTOPREVPRICE")
                by_ticker[t]["high"] = _f("HIGH")
                by_ticker[t]["low"] = _f("LOW")
                by_ticker[t]["open"] = _f("OPEN")
            if page_n == 0:
                break
            start += page_n
            if start > 20000:
                break
    return sorted(by_ticker.values(), key=lambda x: x["ticker"])


def fetch_tqbr_board_ref(*, force: bool = False) -> list[dict]:
    """Полный TQBR с MOEX ISS (пагинация start).

    force=False, память свежая (<10м) → память.
    иначе: сеть; при ошибке → память/диск (stale OK).
    Cold start без сети: диск ≤24ч.
    """
    now = time.time()
    cached = _TQBR_CACHE.get("rows") or []
    at = float(_TQBR_CACHE.get("at") or 0.0)
    mem_fresh = bool(cached) and (now - at) < _MEM_TTL_SEC
    if not force and mem_fresh:
        return list(cached)  # type: ignore[arg-type]

    # Cold / no memory: prefer disk before blocking on ISS
    if not force and not cached:
        disk = _load_tqbr_disk(max_age=_DISK_TTL_SEC)
        if disk:
            _TQBR_CACHE["at"] = now
            _TQBR_CACHE["rows"] = disk
            return list(disk)

    try:
        rows = _fetch_tqbr_board_network()
    except Exception:
        if cached:
            return list(cached)  # type: ignore[arg-type]
        disk = _load_tqbr_disk(max_age=_DISK_TTL_SEC * 7)
        if disk:
            _TQBR_CACHE["at"] = now
            _TQBR_CACHE["rows"] = disk
            return list(disk)
        raise

    _TQBR_CACHE["at"] = now
    _TQBR_CACHE["rows"] = rows
    _save_tqbr_disk(rows)
    return rows


def filter_buyable(
    cash: float,
    *,
    tickers: list[str] | None = None,
    board: list[dict] | None = None,
    local_last: dict[str, float] | None = None,
) -> list[dict]:
    """Тикеры, где цена × лот ≤ cash (минимум 1 лот)."""
    cash = float(max(0.0, cash))
    board = board if board is not None else fetch_tqbr_board_ref()
    want = {t.strip().upper() for t in (tickers or []) if t and str(t).strip()}
    local = {k.upper(): float(v) for k, v in (local_last or {}).items()}
    out: list[dict] = []
    for row in board:
        t = str(row["ticker"]).upper()
        if want and t not in want:
            continue
        lot = max(1, int(row.get("lot") or 1))
        price = row.get("last")
        if price is None or not (isinstance(price, (int, float)) and float(price) > 0):
            price = row.get("prev")
        if (price is None or not float(price) > 0) and t in local:
            price = local[t]
        try:
            px = float(price) if price is not None else 0.0
        except (TypeError, ValueError):
            px = 0.0
        if px <= 0:
            continue
        # 1 лот = lot шт акций; мин. сумма = price × lot (не price × 1)
        lot_cost = px * lot
        if lot_cost > cash + 1e-9:
            continue
        max_lots = int(cash // lot_cost) if lot_cost > 0 else 0
        if max_lots < 1:
            continue
        out.append(
            {
                "ticker": t,
                "name": row.get("name") or t,
                "price": round(px, 6),
                "lot": lot,
                "shares_per_lot": lot,
                "lot_cost": round(lot_cost, 2),
                "max_lots": max_lots,
                "max_shares": max_lots * lot,
                "formula": f"{px:g}₽ × {lot} шт = {lot_cost:.2f}₽/лот",
                "cash": round(cash, 2),
            }
        )
    out.sort(key=lambda x: (x["lot_cost"], x["ticker"]))
    return out


def fetch_candles(security: str, interval: int, date_from: str, date_till: str) -> pd.DataFrame:
    rows: list[dict] = []
    start = 0
    with requests.Session() as sess:
        while True:
            r = _moex_get(
                sess,
                ISS_CANDLES.format(security=security),
                params={
                    "from": date_from,
                    "till": date_till,
                    "interval": interval,
                    "start": start,
                },
                timeout=60,
            )
            r.raise_for_status()
            block = r.json().get("candles", {})
            cols, data = block.get("columns", []), block.get("data", [])
            if not data:
                break
            rows.extend(dict(zip(cols, row)) for row in data)
            if len(data) < 500:
                break
            start += len(data)
            time.sleep(0.05)
    if not rows:
        raise RuntimeError(f"MOEX: no candles for {security}")
    df = pd.DataFrame(rows)
    df["begin"] = pd.to_datetime(df["begin"])
    return df.sort_values("begin").drop_duplicates("begin").reset_index(drop=True)


def load_backup_ohlcv(
    ticker: str, data_dir: Path, *, interval: int = 10
) -> pd.DataFrame | None:
    """Load local parquet backup. ``interval`` selects ``{ticker}_{interval}m.parquet``.

    No silent fallback across bar sizes (1m vs 10m) — callers must fetch the
    matching native base when the file is missing.
    """
    iv = int(interval)
    path = data_dir / "moex_universe_backup" / "parquet" / f"{ticker}_{iv}m.parquet"
    if not path.exists():
        return None
    raw = pd.read_parquet(path)
    if "begin" in raw.columns:
        raw["begin"] = pd.to_datetime(raw["begin"])
        raw = raw.sort_values("begin").drop_duplicates("begin")
    elif isinstance(raw.index, pd.DatetimeIndex):
        raw = raw.sort_index().reset_index().rename(
            columns={raw.index.name or "index": "begin"}
        )
    else:
        return None
    cols = {c.lower(): c for c in raw.columns}
    for need in ("open", "high", "low", "close"):
        if need not in raw.columns and need in cols:
            raw = raw.rename(columns={cols[need]: need})
    if "volume" not in raw.columns:
        for alt in ("value", "vol", "Volume"):
            if alt in raw.columns:
                raw = raw.rename(columns={alt: "volume"})
                break
    return raw.reset_index(drop=True)


def _resolve_range(
    *,
    lookback_days: int,
    date_from: str | None,
    date_to: str | None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    till = pd.Timestamp(date_to) if date_to else pd.Timestamp(datetime.utcnow().date())
    if date_from:
        start = pd.Timestamp(date_from)
    else:
        start = till - pd.Timedelta(days=int(lookback_days))
    if start > till:
        raise ValueError(f"date_from ({start.date()}) > date_to ({till.date()})")
    return start.normalize(), till.normalize()


def load_ticker_ohlcv(
    ticker: str,
    *,
    interval: int,
    lookback_days: int,
    data_dir: Path,
    date_from: str | None = None,
    date_to: str | None = None,
    max_backup_lag_days: int = 3,
) -> pd.DataFrame:
    """Load OHLCV from local backup, extending from MOEX when the backup lags ``till``.

    Previously a large backup was always returned even if it ended weeks earlier than
    ``till``, which froze live model scores on stale feature ends.
    """
    start, till = _resolve_range(
        lookback_days=lookback_days, date_from=date_from, date_to=date_to
    )
    backup_full = load_backup_ohlcv(ticker, data_dir)
    backup: pd.DataFrame | None = None
    backup_end: pd.Timestamp | None = None
    if backup_full is not None and len(backup_full) > 50:
        if "begin" in backup_full.columns:
            mask = (backup_full["begin"] >= start) & (
                backup_full["begin"] <= till + pd.Timedelta(days=1)
            )
            backup = backup_full.loc[mask].reset_index(drop=True)
            if len(backup_full):
                backup_end = pd.Timestamp(backup_full["begin"].max())
        else:
            backup = backup_full
        if backup is not None and len(backup) <= 50:
            backup = None

    lag = pd.Timedelta(days=max(0, int(max_backup_lag_days)))
    backup_fresh = (
        backup is not None
        and len(backup) > 50
        and backup_end is not None
        and backup_end >= till - lag
    )
    if backup_fresh:
        return backup  # type: ignore[return-value]

    if interval not in NATIVE:
        if backup is not None and len(backup) > 50:
            return backup
        raise ValueError(f"interval {interval} not in {NATIVE}")

    # Extend from last backup bar (or full lookback) via MOEX ISS
    fetch_from = start
    if backup_end is not None:
        fetch_from = max(start, (backup_end - pd.Timedelta(days=2)).normalize())
    try:
        live = fetch_candles(
            ticker,
            interval,
            fetch_from.date().isoformat(),
            till.date().isoformat(),
        )
    except Exception:
        if backup is not None and len(backup) > 50:
            return backup
        raise

    if backup is None or len(backup) == 0:
        return live
    if live is None or len(live) == 0:
        return backup

    merged = (
        pd.concat([backup, live], axis=0, ignore_index=True)
        .drop_duplicates("begin", keep="last")
        .sort_values("begin")
        .reset_index(drop=True)
    )
    # Persist extended 10m backup so next load is cheap
    if interval == 10 and backup_full is not None:
        try:
            path = data_dir / "moex_universe_backup" / "parquet" / f"{ticker}_10m.parquet"
            full = (
                pd.concat([backup_full, live], axis=0, ignore_index=True)
                .drop_duplicates("begin", keep="last")
                .sort_values("begin")
                .reset_index(drop=True)
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            full.to_parquet(path, index=False)
        except Exception:
            pass
    return merged
