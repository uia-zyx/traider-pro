from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from typing import Any, Callable

from traider.broker.bcs.client import (
    DATA_ORDER_BOOK,
    DATA_QUOTES,
    MARKET_WS_URL,
    BcsClient,
)

log = logging.getLogger("traider.bcs.ws")


class OrderBookFeed:
    """WebSocket стакан — формат https://trade-api.bcs.ru/websocket/market-data/order-book

    wss://ws.broker.ru/trade-api-market-data-connector/api/v1/market-data/ws
    subscribe: { subscribeType:0, dataType:0, depth, instruments:[{ticker, classCode}] }
    """

    def __init__(self, client: BcsClient):
        self.client = client
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._books: dict[str, dict[str, Any]] = {}
        self._quotes: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._error: str | None = None
        self._connected = False
        self._instruments: list[dict[str, str]] = []
        self._depth = 20
        self.on_book: Callable[[dict[str, Any]], None] | None = None
        # Optional disk recorder root (logs/); set via enable_recording().
        self.record_root: str | None = None

    @property
    def connected(self) -> bool:
        return self._connected and not self._stop.is_set()

    @property
    def last_error(self) -> str | None:
        return self._error

    def books(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._books.items()}

    def book(self, ticker: str) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._books[ticker]) if ticker.upper() in self._books else None

    def quotes(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._quotes.items()}

    def start(
        self,
        instruments: list[dict[str, str]],
        *,
        depth: int = 20,
        also_quotes: bool = True,
    ) -> None:
        self.stop()
        self._stop.clear()
        self._error = None
        self._instruments = [
            {"ticker": i["ticker"].upper(), "classCode": i.get("classCode") or "TQBR"}
            for i in instruments
            if i.get("ticker")
        ]
        self._depth = max(1, min(20, int(depth)))
        if not self._instruments:
            raise ValueError("нужен хотя бы один инструмент")
        self._also_quotes = also_quotes
        self._thread = threading.Thread(target=self._run, name="bcs-orderbook-ws", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._loop and self._loop.is_running():
            self._loop.call_soon_threadsafe(lambda: None)
        # Не блокируем connect/reconnect на join — поток daemon сам умрёт
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.2)
        self._thread = None
        self._connected = False

    def _run(self) -> None:
        try:
            asyncio.run(self._amain())
        except Exception as e:
            self._error = str(e)
            log.exception("order-book ws failed")
            self._connected = False

    async def _amain(self) -> None:
        try:
            import websockets
        except ImportError as e:
            raise RuntimeError("нужен пакет websockets: pip install websockets") from e

        headers = self.client.auth_header()
        async with websockets.connect(
            MARKET_WS_URL,
            additional_headers=headers,
            ping_interval=20,
            ping_timeout=20,
            max_size=4_000_000,
        ) as ws:
            self._connected = True
            # Стакан — dataType: 0 (офиц. docs)
            await ws.send(
                json.dumps(
                    {
                        "subscribeType": 0,
                        "dataType": DATA_ORDER_BOOK,
                        "depth": self._depth,
                        "instruments": self._instruments,
                    }
                )
            )
            if getattr(self, "_also_quotes", True):
                await ws.send(
                    json.dumps(
                        {
                            "subscribeType": 0,
                            "dataType": DATA_QUOTES,
                            "instruments": self._instruments,
                        }
                    )
                )
            while not self._stop.is_set():
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                except Exception as e:
                    self._error = str(e)
                    break
                self._handle_message(raw)
            try:
                await ws.send(
                    json.dumps(
                        {
                            "subscribeType": 1,
                            "dataType": DATA_ORDER_BOOK,
                            "instruments": self._instruments,
                        }
                    )
                )
            except Exception:
                pass
        self._connected = False

    def _handle_message(self, raw: str | bytes) -> None:
        try:
            msg = json.loads(raw)
        except Exception:
            return
        if isinstance(msg, list):
            for item in msg:
                if isinstance(item, dict):
                    self._handle_one(item)
            return
        if isinstance(msg, dict):
            self._handle_one(msg)

    def _handle_one(self, msg: dict[str, Any]) -> None:
        rtype = str(msg.get("responseType") or "")
        errs = msg.get("errors")
        if errs:
            self._error = str(errs[0].get("message") if isinstance(errs[0], dict) else errs)
            log.warning("bcs ws error: %s", self._error)
            return
        ticker = str(msg.get("ticker") or "").upper()
        if not ticker:
            return
        if rtype in ("OrderBook", "OrderBookSuccess"):
            book = {
                "ticker": ticker,
                "classCode": msg.get("classCode") or "TQBR",
                "depth": msg.get("depth"),
                "dateTime": msg.get("dateTime"),
                "bidVolume": msg.get("bidVolume"),
                "askVolume": msg.get("askVolume"),
                "bids": msg.get("bids") or [],
                "asks": msg.get("asks") or [],
                "responseType": rtype,
                "ts": time.time(),
            }
            with self._lock:
                if rtype == "OrderBook" or ticker not in self._books:
                    self._books[ticker] = book
                elif rtype == "OrderBookSuccess":
                    cur = self._books.get(ticker) or {}
                    cur.update({"subscribed": True, "depth": book["depth"], "dateTime": book["dateTime"]})
                    self._books[ticker] = cur
            if rtype == "OrderBook":
                if self.record_root:
                    try:
                        from traider.live.orderbook_recorder import append_snapshot

                        append_snapshot(
                            self.record_root,
                            ticker,
                            {
                                "bids": book.get("bids") or [],
                                "asks": book.get("asks") or [],
                                "bidVolume": book.get("bidVolume"),
                                "askVolume": book.get("askVolume"),
                                "depth": book.get("depth"),
                                "dateTime": book.get("dateTime"),
                                "source": "bcs_ws",
                            },
                            ts=str(book.get("dateTime") or ""),
                        )
                    except Exception:
                        log.exception("orderbook record failed for %s", ticker)
                if self.on_book:
                    try:
                        self.on_book(book)
                    except Exception:
                        pass
            return
        # котировки (dataType 3) — best bid/ask
        if "bid" in msg or "offer" in msg or "last" in msg or rtype.lower().endswith("quote"):
            with self._lock:
                self._quotes[ticker] = {**msg, "ticker": ticker, "ts": time.time()}
