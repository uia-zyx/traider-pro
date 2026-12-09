from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from traider.broker.bcs.client import BcsClient, BcsError

# BCS timeFrame (офиц. docs) ↔ наш candle_interval
_INTERVAL_TO_TF: dict[int, str] = {
    1: "M1",
    5: "M5",
    10: "M5",  # у БКС нет M10 — ближайший M5
    15: "M15",
    30: "M30",
    60: "H1",
    120: "H1",  # 2ч — ресэмпл с H1 на стороне обучения
    360: "H4",  # 6ч — ближайший H4 / ресэмпл
    720: "H4",  # 12ч
    4: "H4",
    24: "D",
    7: "W",
    31: "MN",
}

CANDLES_CHART_URL = (
    "https://be.broker.ru/trade-api-market-data-connector/api/v1/candles-chart"
)


def interval_to_bcs_tf(interval: int) -> str:
    return _INTERVAL_TO_TF.get(int(interval), "M5")


def fetch_bcs_ohlcv(
    ticker: str,
    *,
    interval: int = 10,
    lookback_days: int = 400,
    class_code: str = "TQBR",
    client: BcsClient | None = None,
) -> pd.DataFrame:
    """Исторические свечи БКС → DataFrame begin/open/high/low/close/volume."""
    bp = client or BcsClient()
    if not bp.configured:
        raise BcsError("Для загрузки с БКС нужен BCS_REFRESH_TOKEN")

    tf = interval_to_bcs_tf(interval)
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=max(1, int(lookback_days)))
    params = {
        "classCode": class_code,
        "ticker": ticker.upper(),
        "startDate": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "endDate": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "timeFrame": tf,
    }
    raw = bp._get(CANDLES_CHART_URL, params=params)  # noqa: SLF001 — общий HTTP helper
    rows = _extract_candles(raw)
    if not rows:
        raise RuntimeError(f"BCS: нет свечей для {ticker} ({tf})")

    df = pd.DataFrame(rows)
    df["begin"] = pd.to_datetime(df["begin"], utc=True).dt.tz_localize(None)
    df = df.sort_values("begin").drop_duplicates("begin").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    return df[["begin", "open", "high", "low", "close", "volume"]]


def _extract_candles(raw: Any) -> list[dict]:
    if raw is None:
        return []
    data = raw
    if isinstance(raw, dict):
        data = (
            raw.get("candles")
            or raw.get("data")
            or raw.get("items")
            or raw.get("result")
            or []
        )
        if isinstance(data, dict):
            data = data.get("candles") or data.get("items") or []
    if not isinstance(data, list):
        return []
    out: list[dict] = []
    for c in data:
        if not isinstance(c, dict):
            continue
        begin = c.get("begin") or c.get("dateTime") or c.get("time") or c.get("datetime")
        if begin is None:
            continue
        out.append(
            {
                "begin": begin,
                "open": c.get("open", c.get("o")),
                "high": c.get("high", c.get("h")),
                "low": c.get("low", c.get("l")),
                "close": c.get("close", c.get("c")),
                "volume": c.get("volume", c.get("v", 0)) or 0,
            }
        )
    return out
