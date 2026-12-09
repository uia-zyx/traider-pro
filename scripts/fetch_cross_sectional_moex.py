"""Reproduce the daily MOEX TQBR snapshot for the December 2026 study."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from scripts.moex_backup.download_universe import SYMBOL_PATTERN, fetch_candles
from traider.data.runtime_state import write_json_atomic

ISS_HOST = "iss.moex.com"
HISTORY = "/iss/history/engines/stock/markets/shares/boards/TQBR/securities.json"
SPLITS = "/iss/statistics/engines/stock/splits.json"
RANK_DAYS = pd.date_range("2022-12-26", "2022-12-30").strftime("%Y-%m-%d").tolist()
START = "2022-01-01"
COVERAGE_START = "2024-12-01"
TEST_START = "2025-12-09"
END = "2026-12-08"
ARCHIVE = Path("moex_universe_backup/parquet")


def _history(session: requests.Session, url: str, day: str) -> pd.DataFrame:
    columns = ["SECID", "VALUE", "TRADEDATE"]
    params = {
        "date": day,
        "iss.meta": "off",
        "iss.only": "history,history.cursor",
        "history.columns": ",".join(columns),
    }
    offset = 0
    records: list[list] = []
    for _ in range(10):
        response = session.get(url, params={**params, "start": offset}, timeout=30)
        response.raise_for_status()
        payload = response.json()
        block = payload["history"]
        index, total, page_size = payload["history.cursor"]["data"][0]
        if block["columns"] != columns or index != offset or page_size <= 0:
            raise ValueError(f"{day}: invalid ISS history page at offset {offset}")
        records.extend(block["data"])
        if offset + page_size >= total:
            break
        offset += page_size
    else:
        raise ValueError(f"{day}: ISS history exceeded 10 pages")
    frame = pd.DataFrame(records, columns=columns)
    if len(frame) != total or frame.empty or not frame.SECID.is_unique or not frame.TRADEDATE.eq(day).all():
        raise ValueError(f"{day}: incomplete or duplicate ISS turnover history")
    return frame


def _split_events(session: requests.Session, url: str) -> list[dict]:
    response = session.get(url, params={"iss.meta": "off", "iss.only": "splits"}, timeout=30)
    response.raise_for_status()
    block = response.json()["splits"]
    return [
        event
        for event in (dict(zip(block["columns"], row, strict=True)) for row in block["data"])
        if START <= event["tradedate"] <= END
    ]


def _save_parquet(frame: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".parquet", delete=False) as handle:
        staged = Path(handle.name)
    try:
        frame.to_parquet(staged, index=False)
        checksum = sha256(staged.read_bytes()).hexdigest()
        staged.replace(path)
        return checksum
    finally:
        staged.unlink(missing_ok=True)


def _validate_candles(ticker: str, frame: pd.DataFrame) -> None:
    if frame.empty:
        raise ValueError(f"{ticker}: ISS returned no daily candles")
    prices = frame[["open", "high", "low", "close"]]
    activity = frame[["volume", "value"]]
    begin = frame["begin"]
    if (
        not begin.is_unique or not begin.is_monotonic_increasing
        or not begin.between(START, END).all() or not begin.eq(begin.dt.normalize()).all()
        or not (np.isfinite(prices) & prices.gt(0)).all(axis=None)
        or not (np.isfinite(activity) & activity.ge(0)).all(axis=None)
        or not (prices[["open", "close"]].min(axis=1) >= prices["low"]).all()
        or not (prices[["open", "close"]].max(axis=1) <= prices["high"]).all()
    ):
        raise ValueError(f"{ticker}: invalid TQBR candles")


def fetch_snapshot(root: Path, *, scheme: str = "https") -> dict:
    if scheme not in {"https", "http"}:
        raise ValueError(f"unsupported ISS scheme: {scheme}")
    base = f"{scheme}://{ISS_HOST}"
    with requests.Session() as session:
        session.max_redirects = 0
        adapter = HTTPAdapter(max_retries=Retry(
            total=4, status_forcelist=(429, 500, 502, 503, 504), backoff_factor=0.5,
            allowed_methods={"GET"}, raise_on_status=False,
        ))
        session.mount(f"{base}/", adapter)
        daily = pd.concat([_history(session, base + HISTORY, day) for day in RANK_DAYS])
        daily["VALUE"] = pd.to_numeric(daily["VALUE"], errors="raise")
        ranking = daily.groupby("SECID", as_index=False)["VALUE"].sum()
        ranked = ranking.sort_values(["VALUE", "SECID"], ascending=[False, True]).head(30)
        if len(ranked) != 30 or not all(SYMBOL_PATTERN.fullmatch(t) for t in ranked["SECID"]):
            raise ValueError("ISS did not provide 30 valid ranked TQBR tickers")
        splits = _split_events(session, base + SPLITS)

        frames = {}
        for ticker in ranked["SECID"]:
            frame = fetch_candles(
                ticker, 24, START, END, session, board="TQBR", scheme=scheme, max_pages=8,
            )
            _validate_candles(ticker, frame)
            frames[ticker] = frame
            print(f"{ticker}: {len(frame)} sessions", flush=True)

    weekdays = {
        ticker: frame.loc[frame["begin"].dt.dayofweek.lt(5) & frame["volume"].gt(0)]
        for ticker, frame in frames.items()
    }
    calendar = pd.DatetimeIndex(pd.concat([frame["begin"] for frame in weekdays.values()]).unique()).sort_values()
    pre = calendar[(calendar >= COVERAGE_START) & (calendar < TEST_START)]
    heldout = calendar[(calendar >= TEST_START) & (calendar <= END)]
    if pre.empty or heldout.empty:
        raise ValueError("ISS did not provide sessions for both the eligibility window and holdout")

    split_names = {event["secid"] for event in splits if event["tradedate"] < TEST_START}
    eligible = []
    entries = []
    for ticker, turnover in ranked.itertuples(index=False, name=None):
        frame = frames[ticker]
        filename = f"{ticker}_1d.parquet"
        checksum = _save_parquet(frame, root / ARCHIVE / filename)
        weekday = weekdays[ticker]
        missing_pre = pre.difference(weekday["begin"]).strftime("%Y-%m-%d").tolist()
        missing_oos = heldout.difference(weekday["begin"]).strftime("%Y-%m-%d").tolist()
        row = {
            "ticker": ticker, "turnover_rub": float(turnover), "candles": len(frame), "archive_sha256": checksum,
            "missing_pre_holdout_weekdays": missing_pre, "missing_holdout_weekdays": missing_oos,
            "official_splits": [event for event in splits if event["secid"] == ticker],
        }
        if not missing_pre and ticker not in split_names:
            row["weekday_sha256"] = _save_parquet(weekday, root / "weekday" / ARCHIVE / filename)
            eligible.append(ticker)
        entries.append(row)
        write_json_atomic(root / ARCHIVE / f"{ticker}_1d.json", row)

    report = {
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "turnover_source": base + HISTORY, "split_source": base + SPLITS,
        "turnover_days": RANK_DAYS, "turnover_ranking": entries,
        "data_start": START, "eligibility_start": COVERAGE_START, "holdout_start": TEST_START,
        "data_end": END, "eligibility_sessions": len(pre), "holdout_sessions": len(heldout),
        "tickers": eligible, "weekday_data_dir": str(root / "weekday"),
    }
    write_json_atomic(root / "manifest.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/cross-sectional-2026"))
    parser.add_argument("--iss-scheme", choices=["https", "http"], default="https")
    args = parser.parse_args()
    manifest = fetch_snapshot(args.data_dir, scheme=args.iss_scheme)
    print(f"Weekday archive: {manifest['weekday_data_dir']}")
    print(", ".join(manifest["tickers"]))


if __name__ == "__main__":
    main()
