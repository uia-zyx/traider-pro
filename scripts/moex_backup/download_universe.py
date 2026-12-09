"""
Бэкап OHLCV с MOEX ISS: все тикеры из tickers.py, интервалы 10m/1h/1d, с 2022-01-01.

Сохранение:
  data/moex_universe_backup/parquet/{TICKER}_{interval}.parquet
  data/moex_universe_backup/moex_universe.sqlite   (одна БД-бэкап)
  data/moex_universe_backup/manifest.csv
  data/moex_universe_backup/errors.log

Запуск:
  python scripts/moex_backup/download_universe.py
  python scripts/moex_backup/download_universe.py --force
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

# чтобы работало и как python -m, и как прямой скрипт
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from tickers import DATE_FROM, INTERVALS, TICKERS  # noqa: E402

ISS_CANDLES = (
    "https://iss.moex.com/iss/engines/stock/markets/shares/"
    "securities/{security}/candles.json"
)
PAGE_SLEEP = 0.08
TICKER_SLEEP = 0.25


def _out_dir() -> Path:
    d = _ROOT / "data" / "moex_universe_backup"
    (d / "parquet").mkdir(parents=True, exist_ok=True)
    return d


def fetch_candles(
    security: str,
    interval: int,
    date_from: str,
    date_till: str,
    session: requests.Session,
) -> pd.DataFrame:
    rows: list[dict] = []
    start = 0
    while True:
        r = session.get(
            ISS_CANDLES.format(security=security),
            params={
                "from": date_from,
                "till": date_till,
                "interval": interval,
                "start": start,
            },
            timeout=90,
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
        time.sleep(PAGE_SLEEP)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["begin"] = pd.to_datetime(df["begin"])
    keep = [c for c in ("begin", "open", "high", "low", "close", "volume", "value") if c in df.columns]
    df = df[keep].sort_values("begin").drop_duplicates("begin").reset_index(drop=True)
    return df


def resolve_ticker(
    primary: str,
    aliases: tuple[str, ...],
    interval: int,
    date_from: str,
    date_till: str,
    session: requests.Session,
) -> tuple[str, pd.DataFrame]:
    for sec in (primary, *aliases):
        df = fetch_candles(sec, interval, date_from, date_till, session)
        if not df.empty:
            return sec, df
    return primary, pd.DataFrame()


def parquet_path(out: Path, ticker: str, interval_tag: str) -> Path:
    return out / "parquet" / f"{ticker}_{interval_tag}.parquet"


def init_sqlite(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS candles (
            ticker TEXT NOT NULL,
            resolved_security TEXT NOT NULL,
            category TEXT NOT NULL,
            name TEXT NOT NULL,
            interval_code INTEGER NOT NULL,
            interval_tag TEXT NOT NULL,
            begin TEXT NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume REAL,
            value REAL,
            PRIMARY KEY (ticker, interval_tag, begin)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS download_meta (
            ticker TEXT NOT NULL,
            interval_tag TEXT NOT NULL,
            resolved_security TEXT,
            category TEXT,
            name TEXT,
            rows INTEGER,
            date_from TEXT,
            date_till TEXT,
            status TEXT,
            error TEXT,
            updated_at TEXT,
            PRIMARY KEY (ticker, interval_tag)
        )
        """
    )
    conn.commit()
    return conn


def upsert_sqlite(
    conn: sqlite3.Connection,
    ticker: str,
    resolved: str,
    category: str,
    name: str,
    interval_code: int,
    interval_tag: str,
    df: pd.DataFrame,
) -> None:
    conn.execute(
        "DELETE FROM candles WHERE ticker = ? AND interval_tag = ?",
        (ticker, interval_tag),
    )
    if df.empty:
        conn.commit()
        return

    payload = df.copy()
    payload.insert(0, "ticker", ticker)
    payload.insert(1, "resolved_security", resolved)
    payload.insert(2, "category", category)
    payload.insert(3, "name", name)
    payload.insert(4, "interval_code", interval_code)
    payload.insert(5, "interval_tag", interval_tag)
    payload["begin"] = payload["begin"].dt.strftime("%Y-%m-%d %H:%M:%S")
    for col in ("volume", "value"):
        if col not in payload.columns:
            payload[col] = None

    cols = [
        "ticker",
        "resolved_security",
        "category",
        "name",
        "interval_code",
        "interval_tag",
        "begin",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "value",
    ]
    conn.executemany(
        f"INSERT OR REPLACE INTO candles ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})",
        payload[cols].itertuples(index=False, name=None),
    )
    conn.commit()


def write_meta(
    conn: sqlite3.Connection,
    ticker: str,
    interval_tag: str,
    resolved: str,
    category: str,
    name: str,
    rows: int,
    date_from: str,
    date_till: str,
    status: str,
    error: str = "",
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO download_meta
        (ticker, interval_tag, resolved_security, category, name, rows,
         date_from, date_till, status, error, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            ticker,
            interval_tag,
            resolved,
            category,
            name,
            rows,
            date_from,
            date_till,
            status,
            error,
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    conn.commit()


def write_manifest(out: Path, conn: sqlite3.Connection) -> None:
    df = pd.read_sql_query(
        """
        SELECT ticker, resolved_security, category, name, interval_tag, rows,
               date_from, date_till, status, error, updated_at
        FROM download_meta
        ORDER BY category, ticker, interval_tag
        """,
        conn,
    )
    path = out / "manifest.csv"
    df.to_csv(path, index=False)
    print(f"[MANIFEST] {path} | rows={len(df)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="MOEX universe OHLCV backup")
    parser.add_argument("--force", action="store_true", help="перекачать даже если parquet есть")
    parser.add_argument("--from", dest="date_from", default=DATE_FROM)
    parser.add_argument(
        "--till",
        dest="date_till",
        default=datetime.now(timezone.utc).date().isoformat(),
    )
    parser.add_argument(
        "--intervals",
        default="10,60,24",
        help="коды ISS через запятую (по умолчанию 10m,1h,1d)",
    )
    args = parser.parse_args()

    interval_codes = [int(x.strip()) for x in args.intervals.split(",") if x.strip()]
    for code in interval_codes:
        if code not in INTERVALS:
            raise SystemExit(f"Неизвестный interval={code}, доступны {list(INTERVALS)}")

    out = _out_dir()
    db_path = out / "moex_universe.sqlite"
    err_log = out / "errors.log"
    conn = init_sqlite(db_path)

    total = len(TICKERS) * len(interval_codes)
    done = 0
    ok_n = 0
    skip_n = 0
    fail_n = 0

    print(
        f"[START] tickers={len(TICKERS)} intervals={interval_codes} "
        f"range=[{args.date_from}..{args.date_till}] out={out}",
        flush=True,
    )

    with requests.Session() as session, err_log.open("a", encoding="utf-8") as elog:
        session.headers.update({"User-Agent": "traider_pro-moex-backup/1.0"})
        for ticker, category, name, aliases in TICKERS:
            for code in interval_codes:
                done += 1
                tag = INTERVALS[code]
                pq = parquet_path(out, ticker, tag)
                prefix = f"[{done}/{total}] {ticker}/{tag}"

                if pq.exists() and not args.force:
                    try:
                        existing = pd.read_parquet(pq)
                        n = len(existing)
                        skip_n += 1
                        write_meta(
                            conn,
                            ticker,
                            tag,
                            ticker,
                            category,
                            name,
                            n,
                            args.date_from,
                            args.date_till,
                            "skipped_exists",
                        )
                        print(f"{prefix} SKIP exists rows={n}", flush=True)
                        continue
                    except Exception as exc:  # noqa: BLE001
                        print(f"{prefix} broken parquet, re-download: {exc}", flush=True)

                try:
                    resolved, df = resolve_ticker(
                        ticker, aliases, code, args.date_from, args.date_till, session
                    )
                    if df.empty:
                        fail_n += 1
                        msg = "empty response for primary+aliases"
                        write_meta(
                            conn,
                            ticker,
                            tag,
                            ticker,
                            category,
                            name,
                            0,
                            args.date_from,
                            args.date_till,
                            "empty",
                            msg,
                        )
                        elog.write(f"{datetime.now(timezone.utc).isoformat()} {prefix} {msg}\n")
                        print(f"{prefix} EMPTY", flush=True)
                    else:
                        df.to_parquet(pq, index=False)
                        upsert_sqlite(conn, ticker, resolved, category, name, code, tag, df)
                        write_meta(
                            conn,
                            ticker,
                            tag,
                            resolved,
                            category,
                            name,
                            len(df),
                            args.date_from,
                            args.date_till,
                            "ok",
                        )
                        ok_n += 1
                        print(
                            f"{prefix} OK sec={resolved} rows={len(df)} "
                            f"[{df['begin'].iloc[0]} .. {df['begin'].iloc[-1]}]",
                            flush=True,
                        )
                except Exception as exc:  # noqa: BLE001
                    fail_n += 1
                    tb = traceback.format_exc()
                    write_meta(
                        conn,
                        ticker,
                        tag,
                        ticker,
                        category,
                        name,
                        0,
                        args.date_from,
                        args.date_till,
                        "error",
                        str(exc),
                    )
                    elog.write(f"{datetime.now(timezone.utc).isoformat()} {prefix}\n{tb}\n")
                    print(f"{prefix} ERROR {exc}", flush=True)

                time.sleep(TICKER_SLEEP)
                if done % 10 == 0:
                    write_manifest(out, conn)

    write_manifest(out, conn)
    conn.close()
    print(
        f"[DONE] ok={ok_n} skipped={skip_n} fail/empty={fail_n} "
        f"db={db_path} parquet={out / 'parquet'}",
        flush=True,
    )
    return 0 if fail_n == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
