"""Public OHLCV adapters for equities and spot crypto."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from traider.data.moex import load_backup_ohlcv
from traider.data.resample import resample_ohlcv

MOEX_TZ = ZoneInfo("Europe/Moscow")
MOEX_INTERVALS = {"1m": 1, "10m": 10, "1h": 60, "1d": 24}
CRYPTO_INTERVALS = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}
FIELDS = ("open", "high", "low", "close", "volume")
PROVIDERS = {
    "moex": {"name": "MOEX ISS", "market": "equities", "examples": ["SBER", "LKOH", "GAZP"],
             "intervals": list(MOEX_INTERVALS)},
    "binance": {"name": "Binance Spot", "market": "crypto", "examples": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
                "intervals": list(CRYPTO_INTERVALS)},
    "kraken": {"name": "Kraken Spot", "market": "crypto", "examples": ["XBTUSD", "ETHUSD", "SOLEUR"],
               "intervals": list(CRYPTO_INTERVALS)},
}


class MarketProviderError(RuntimeError):
    """The provider does not currently return valid candles."""


class MarketSymbolNotFound(MarketProviderError):
    """The requested instrument has no candles."""


@dataclass(frozen=True)
class MarketCandles:
    source: str
    candles: list[dict[str, int | float]]


def _get(url: str, **params: Any) -> Any:
    try:
        response = requests.get(url, params=params, timeout=(3, 5))
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status in (400, 404):
            raise MarketSymbolNotFound("Инструмент не найден у провайдера") from exc
        reason = f"HTTP {status}" if status else "ошибка соединения"
        raise MarketProviderError(f"Провайдер временно недоступен ({reason})") from exc
    except ValueError as exc:
        raise MarketProviderError("Провайдер вернул некорректный ответ") from exc


def _pack(timestamp: int, values: Any) -> dict[str, int | float]:
    prices = tuple(map(float, values))
    open_, high, low, close, volume = prices
    if (
        timestamp <= 0 or not all(map(math.isfinite, prices)) or low <= 0 or volume < 0
        or high < max(open_, close) or low > min(open_, close)
    ):
        raise ValueError("invalid OHLCV")
    return {"time": timestamp, **dict(zip(FIELDS, prices, strict=True))}


def _binance(symbol: str, interval: str, limit: int, now: datetime) -> list[dict]:
    rows = _get(
        "https://data-api.binance.vision/api/v3/klines", symbol=symbol, interval=interval, limit=limit + 1,
    )
    now_ms = int(now.timestamp() * 1000)
    return [_pack(int(row[0]) // 1000, row[1:6]) for row in rows if int(row[6]) < now_ms]


def _kraken(symbol: str, interval: str, now: datetime) -> list[dict]:
    payload = _get("https://api.kraken.com/0/public/OHLC", pair=symbol, interval=CRYPTO_INTERVALS[interval])
    if errors := payload["error"]:
        if any("Unknown asset pair" in error for error in errors):
            raise MarketSymbolNotFound("Инструмент не найден у провайдера")
        raise MarketProviderError("Kraken отклонил запрос данных")
    rows = next((value for key, value in payload["result"].items() if key != "last"), [])
    # Kraken always includes a final open bar. Check the boundary as well.
    delta = CRYPTO_INTERVALS[interval] * 60
    return [_pack(int(row[0]), [*row[1:5], row[6]]) for row in rows[:-1]
            if int(row[0]) + delta <= now.timestamp()]


def _moex_time(value: Any) -> int:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize(MOEX_TZ)
    return int(stamp.timestamp())


def _moex(symbol: str, interval: str, limit: int, now: datetime) -> list[dict]:
    step = MOEX_INTERVALS[interval]
    # Request a bounded range that covers non-trading hours, weekends and holidays.
    days = max(5, math.ceil(limit / {"1m": 540, "10m": 54, "1h": 9, "1d": 1}[interval] * 1.8) + 4)
    start_date = (now.astimezone(MOEX_TZ).date() - timedelta(days=days)).isoformat()
    url = f"https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/securities/{symbol}/candles.json"
    candles: list[dict] = []
    offset = 0
    for _ in range(14):
        result = _get(url, interval=step, start=offset, **{"from": start_date, "iss.meta": "off"})
        table = result["candles"]
        if not table["data"]:
            break
        for record in table["data"]:
            row = dict(zip(table["columns"], record, strict=True))
            if _moex_time(row["end"]) < now.timestamp():
                candles.append(_pack(_moex_time(row["begin"]), [row[name] for name in FIELDS]))
        offset += len(table["data"])
        if len(table["data"]) < 500:
            break
    return candles


def _moex_archive(symbol: str, interval: str, now: datetime, data_dir: Path, limit: int) -> list[dict]:
    step = MOEX_INTERVALS[interval]
    frame = load_backup_ohlcv(symbol, data_dir, interval=step)
    if frame is None and interval in ("1h", "1d"):
        base = load_backup_ohlcv(symbol, data_dir, interval=10)
        if base is not None and not base.empty:
            frame = resample_ohlcv(base, step)
    if frame is None:
        return []
    delta_seconds = (1440 if interval == "1d" else step) * 60
    rows = frame[["begin", *FIELDS]].tail(limit + 1).itertuples(index=False, name=None)
    return [_pack(stamp, values) for begin, *values in rows
            if (stamp := _moex_time(begin)) + delta_seconds <= now.timestamp()]


def get_candles(
    provider: str, symbol: str, interval: str, limit: int, *, data_dir: Path,
    now: datetime | None = None,
) -> MarketCandles:
    now = now or datetime.now(timezone.utc)
    source = "exchange"
    try:
        if provider == "binance":
            candles = _binance(symbol, interval, limit, now)
        elif provider == "kraken":
            candles = _kraken(symbol, interval, now)
        else:
            try:
                candles = _moex(symbol, interval, limit, now)
            except MarketProviderError:
                candles = _moex_archive(symbol, interval, now, data_dir, limit)
                if not candles:
                    raise
                source = "archive"
    except (TypeError, ValueError, IndexError, KeyError) as exc:
        raise MarketProviderError("Провайдер вернул некорректные свечи") from exc
    if not candles:
        raise MarketSymbolNotFound("За этот период свечи для инструмента не найдены")
    by_time = {row["time"]: row for row in candles}
    return MarketCandles(source, [by_time[stamp] for stamp in sorted(by_time)[-limit:]])
