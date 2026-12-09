from __future__ import annotations

import re
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from traider.api.deps import data_dir
from traider.api.schemas import FetchDataRequest
from traider.data.moex import load_backup_ohlcv, load_ticker_ohlcv

router = APIRouter(prefix="/data", tags=["data"])

_TICKER_RE = re.compile(r"^[A-Z0-9._-]{1,32}$")
_TICKERS_CACHE: dict[str, object] = {"at": 0.0, "rows": []}
_TICKERS_TTL_SEC = 60.0


def _backup_root() -> Path:
    return data_dir() / "moex_universe_backup" / "parquet"


def _list_parquet_tickers(*, detail: bool = False) -> list[dict]:
    """Список локальных тикеров без чтения parquet (быстро).

    Количество строк читается из метаданных. detail=True добавляет диапазон дат.
    """
    now = time.time()
    cached = _TICKERS_CACHE.get("rows") or []
    at = float(_TICKERS_CACHE.get("at") or 0.0)
    root = _backup_root()
    if not detail and cached and _TICKERS_CACHE.get("root") == root and now - at < _TICKERS_TTL_SEC:
        return list(cached)  # type: ignore[arg-type]

    items: list[dict] = []
    if root.exists():
        for path in sorted(root.glob("*_10m.parquet")):
            ticker = path.name.replace("_10m.parquet", "").upper()
            meta: dict = {"ticker": ticker, "path": str(path), "source": "backup"}
            try:
                meta["rows"] = pq.read_metadata(path).num_rows
            except (OSError, ValueError):
                meta["rows"] = None
            if detail:
                try:
                    df = pd.read_parquet(path, columns=["begin"])
                    begin = pd.to_datetime(df["begin"])
                    meta["from"] = str(begin.min())
                    meta["to"] = str(begin.max())
                except (OSError, ValueError, KeyError):
                    pass
            items.append(meta)
    uploads = data_dir() / "uploads"
    if uploads.exists():
        for path in sorted(uploads.glob("*.*")):
            ticker = path.stem.upper()
            if not _TICKER_RE.match(ticker):
                continue
            items.append({"ticker": ticker, "path": str(path), "source": "upload"})
    seen: dict[str, dict] = {}
    for it in items:
        prev = seen.get(it["ticker"])
        if prev is None or (prev.get("source") == "upload" and it.get("source") == "backup"):
            seen[it["ticker"]] = it
    rows = sorted(seen.values(), key=lambda x: x["ticker"])
    if not detail:
        _TICKERS_CACHE["root"] = root
        _TICKERS_CACHE["at"] = now
        _TICKERS_CACHE["rows"] = rows
    return rows


def _load_ohlc_frame(ticker: str) -> pd.DataFrame:
    ticker = ticker.upper()
    if not _TICKER_RE.match(ticker):
        raise HTTPException(status_code=400, detail="invalid ticker")

    upload_csv = data_dir() / "uploads" / f"{ticker}.csv"
    upload_pq = data_dir() / "uploads" / f"{ticker}.parquet"
    if upload_pq.exists():
        df = pd.read_parquet(upload_pq)
    elif upload_csv.exists():
        df = pd.read_csv(upload_csv)
    else:
        backup = load_backup_ohlcv(ticker, data_dir())
        if backup is None:
            raise HTTPException(status_code=404, detail="ticker data not found")
        df = backup

    if "begin" not in df.columns:
        raise HTTPException(status_code=400, detail="missing begin column")
    df = df.copy()
    df["begin"] = pd.to_datetime(df["begin"])
    df = df.sort_values("begin")
    for col in ("open", "high", "low", "close"):
        if col not in df.columns:
            raise HTTPException(status_code=400, detail=f"missing {col}")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    return df


def _downsample(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Keep the most recent bars — never stride-sample.

    Stride downsample (``iloc[::step]``) turns 10m history into ~hourly/daily
    spacing on the chart while the UI still says «10м». Take ``tail(limit)``
    so native MOEX interval spacing is preserved.
    """
    if len(df) <= limit:
        return df
    return df.tail(limit)


@router.get("/tickers")
def list_tickers(detail: bool = False) -> list[dict]:
    return _list_parquet_tickers(detail=bool(detail))


def _local_last_closes(tickers: list[str] | None = None) -> dict[str, float]:
    """Последний close из локальных parquet (только для явного списка тикеров)."""
    if not tickers:
        return {}
    want = {t.upper() for t in tickers if t}
    out: dict[str, float] = {}
    for t in want:
        try:
            df = _load_ohlc_frame(t)
            if df.empty:
                continue
            out[t] = float(df["close"].iloc[-1])
        except Exception:
            continue
    return out


@router.get("/board")
def tqbr_board(force: bool = False) -> dict:
    """TQBR: лотность + last/prev (кэш по умолчанию; force=true — с ISS)."""
    from traider.data.moex import fetch_tqbr_board_ref

    try:
        rows = fetch_tqbr_board_ref(force=bool(force))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"MOEX ISS: {e}") from e
    return {"n": len(rows), "source": "moex_iss", "instruments": rows}

@router.get("/buyable")
def buyable_tickers(
    cash: float,
    tickers: str | None = None,
) -> dict:
    """Акции TQBR, которые можно купить минимум 1 лотом на данный кэш."""
    from traider.data.moex import filter_buyable

    if cash < 0:
        raise HTTPException(status_code=400, detail="cash must be >= 0")
    tlist = None
    if tickers:
        tlist = [x.strip().upper() for x in tickers.split(",") if x.strip()]
    local: dict[str, float] = {}
    try:
        local = _local_last_closes(tlist)
    except Exception:
        local = {}
    try:
        rows = filter_buyable(float(cash), tickers=tlist, local_last=local)
    except Exception as e:
        # ISS недоступен — только локальные close, lot=1
        rows = []
        for t, px in sorted(local.items()):
            if px <= 0:
                continue
            if px > float(cash):
                continue
            max_lots = int(float(cash) // px)
            if max_lots < 1:
                continue
            rows.append(
                {
                    "ticker": t,
                    "name": t,
                    "price": round(px, 6),
                    "lot": 1,
                    "lot_cost": round(px, 2),
                    "max_lots": max_lots,
                    "max_shares": max_lots,
                    "cash": round(float(cash), 2),
                }
            )
        if not rows and not local:
            raise HTTPException(status_code=502, detail=f"buyable: {e}") from e
    return {
        "cash": round(float(cash), 2),
        "n": len(rows),
        "buyable": rows,
        "note": "Критерий: price × lot ≤ cash (минимум 1 лот TQBR).",
    }


@router.get("/{ticker}/ohlc")
def get_ohlc(
    ticker: str,
    from_: str | None = None,
    to: str | None = None,
    limit: int = 5000,
    interval: int = 10,
    fetch: bool = False,
    lookback_days: int | None = None,
) -> dict:
    """OHLC for chart. interval: MOEX 1/10/60/4/24/7/31 + 30 (resample from 10m).

    ``fetch=true`` — нативный TF с MOEX ISS (30м = ISS 10м → resample).
    ``fetch=false`` — локальный 10м parquet обучения (moex_universe_backup).
    """
    from traider.data.resample import resample_ohlcv
    from traider.timeframes import timeframe_label

    limit = max(100, min(int(limit), 20000))
    interval = int(interval)
    allowed = {1, 10, 30, 60, 4, 24, 7, 31}
    if interval not in allowed:
        raise HTTPException(status_code=400, detail=f"interval must be one of {sorted(allowed)}")

    source = "local"
    df: pd.DataFrame | None = None

    default_lb = {
        1: 10,
        10: 30,
        30: 60,
        60: 120,
        4: 180,
        24: 800,
        7: 1500,
        31: 3650,
    }.get(interval, 120)
    lb = int(lookback_days) if lookback_days is not None else default_lb
    lb = max(5, min(lb, 4000))

    # 30м нет в ISS — тянем 10м и ресемплим.
    fetch_iv = 10 if interval == 30 else interval

    # Только явный fetch=true ходит в ISS. Иначе — кэш обучения.
    if fetch:
        try:
            from traider.data.moex import load_ticker_ohlcv

            df = load_ticker_ohlcv(
                ticker.upper(),
                interval=fetch_iv,
                lookback_days=lb,
                data_dir=data_dir(),
            )
            if interval == 30 and df is not None:
                df = resample_ohlcv(df, 30)
                source = "moex:10→30"
            else:
                source = f"moex:{interval}"
        except Exception:
            df = None

    if df is None:
        df = _load_ohlc_frame(ticker)
        source = "train:10m" if interval == 10 else "local"
        if interval != 10:
            df = resample_ohlcv(df, interval)
            source = f"train→{interval}"
        # Clip to lookback so sim doesn't dump 2022→now (110k bars).
        if lookback_days is not None or not fetch:
            cut = pd.Timestamp(df["begin"].max()) - pd.Timedelta(days=lb)
            df = df[df["begin"] >= cut]

    if from_:
        df = df[df["begin"] >= pd.Timestamp(from_)]
    if to:
        df = df[df["begin"] <= pd.Timestamp(to)]
    df = _downsample(df, limit)
    candles = []
    for row in df.itertuples(index=False):
        ts = int(pd.Timestamp(row.begin).timestamp())
        candles.append(
            {
                "time": ts,
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
                "volume": float(getattr(row, "volume", 0.0) or 0.0),
            }
        )
    return {
        "ticker": ticker.upper(),
        "interval": interval,
        "interval_label": timeframe_label(interval),
        "source": source,
        "candles": candles,
        "count": len(candles),
    }


@router.post("/upload")
async def upload_data(
    file: UploadFile = File(...),
    ticker: str = Form(...),
) -> dict:
    ticker = ticker.strip().upper()
    if not _TICKER_RE.match(ticker):
        raise HTTPException(status_code=400, detail="invalid ticker")
    name = file.filename or ""
    suffix = Path(name).suffix.lower()
    if suffix not in (".csv", ".parquet"):
        raise HTTPException(status_code=400, detail="only .csv or .parquet")
    dest_dir = data_dir() / "uploads"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{ticker}{suffix}"
    content = await file.read()
    dest.write_bytes(content)
    # Validate readable
    try:
        _load_ohlc_frame(ticker)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    return {"ok": True, "ticker": ticker, "path": str(dest)}


@router.post("/fetch")
def fetch_data(body: FetchDataRequest) -> dict:
    source = (body.source or "moex").lower()
    # Persist RL base bars: 1m (for 5/15) or 10m (for 10/30/…/12h). Never store hourly as 10m.
    req_iv = max(1, int(body.interval or 10))
    if req_iv < 10 or req_iv % 10 != 0:
        store_iv, fetch_iv = 1, 1
    else:
        store_iv, fetch_iv = 10, 10
    results = []
    for raw in body.tickers:
        ticker = raw.strip().upper()
        if not _TICKER_RE.match(ticker):
            results.append({"ticker": raw, "ok": False, "error": "invalid", "source": source})
            continue
        try:
            if source == "bcs":
                from traider.data.bcs_fetch import fetch_bcs_ohlcv

                df = fetch_bcs_ohlcv(
                    ticker,
                    interval=fetch_iv,
                    lookback_days=body.lookback_days,
                    class_code=body.class_code or "TQBR",
                )
                tag = "bcs"
            else:
                df = load_ticker_ohlcv(
                    ticker,
                    interval=fetch_iv,
                    lookback_days=body.lookback_days,
                    data_dir=data_dir(),
                )
                tag = "moex"
            out_dir = _backup_root()
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"{ticker}_{store_iv}m.parquet"
            save = df.copy()
            save.to_parquet(path, index=False)
            results.append(
                {
                    "ticker": ticker,
                    "ok": True,
                    "rows": int(len(df)),
                    "path": str(path),
                    "source": tag,
                    "interval": store_iv,
                }
            )
        except Exception as e:
            results.append({"ticker": ticker, "ok": False, "error": str(e), "source": source})
    return {"results": results, "source": source, "interval": store_iv}
