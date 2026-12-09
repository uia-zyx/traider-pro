from __future__ import annotations

import logging
import threading
import time
from typing import Any, Literal

from traider.broker.bcs.client import (
    ORDER_LIMIT,
    ORDER_MARKET,
    SIDE_BUY,
    SIDE_SELL,
    BcsClient,
    BcsError,
    parse_instrument_meta,
    parse_positions,
    portfolio_summary,
)
from traider.broker.bcs.market_ws import OrderBookFeed
from traider.broker.virtual import VirtualPortfolio
from traider.portfolio.margin import parse_discounts_payload, summarize_discounts

log = logging.getLogger("traider.bcs.session")

TradingMode = Literal["offline", "virtual", "real"]

_lock = threading.Lock()
_SESSION: "BcsLiveSession | None" = None


def _pf_cash(portfolio: dict[str, Any] | None) -> float | None:
    if not portfolio:
        return None
    for key in ("cash_free_rub", "cash", "buying_power", "cash_rub"):
        if portfolio.get(key) is not None:
            return float(portfolio[key])
    return None


def _pf_equity(portfolio: dict[str, Any] | None) -> float | None:
    if not portfolio:
        return None
    for key in ("equity_rub", "equity"):
        if portfolio.get(key) is not None:
            return float(portfolio[key])
    return None


class BcsLiveSession:
    """Live: offline | virtual (вирт. кэш + котировки) | real (реальные заявки БКС)."""

    def __init__(self) -> None:
        self.client = BcsClient()
        self.feed = OrderBookFeed(self.client)
        self.trading_mode: TradingMode = "offline"
        self.connected = False
        self.connected_at: float | None = None
        self.detail: str | None = None
        self._portfolio_cache: dict[str, Any] | None = None
        self._portfolio_at = 0.0
        self.last_orders: list[dict[str, Any]] = []
        self.watch_tickers: list[str] = []
        self.virtual = VirtualPortfolio()
        self.brackets: list[dict[str, Any]] = []
        self.market_data_only = False  # virtual: WS котировки без торгового client_id
        self._discounts_cache: dict[str, float] = {}
        self._discounts_raw: list[dict[str, Any]] = []
        self._discounts_at = 0.0
        self._limits_cache: dict[str, Any] | None = None
        self._instruments_meta: dict[str, dict[str, Any]] = {}
        self._instruments_at = 0.0
        # Persist live orderbook JSONL under logs/orderbook/YYYYMMDD/
        self.orderbook_record_root: str | None = "logs"

    def enable_orderbook_recording(self, root: str | None = "logs") -> None:
        """Attach append-only JSONL recorder to the live OrderBookFeed."""
        self.orderbook_record_root = root
        self.feed.record_root = root

    def status(self) -> dict[str, Any]:
        paper_ok = False
        try:
            from traider.api.deps import checkpoint_dir

            paper_ok = (checkpoint_dir() / "live_trace.json").exists()
        except Exception:
            pass

        mode = self.trading_mode
        if mode == "offline":
            mode_ui = "paper" if paper_ok else "template"
        else:
            mode_ui = mode  # virtual | real

        prices = self._last_prices()
        virt = self.virtual.summary(prices) if mode == "virtual" else None
        portfolio = None
        if self.connected:
            try:
                portfolio = self.refresh_portfolio(force=False)
            except Exception as e:
                log.warning("status portfolio: %s", e)

        # margin: не дёргаем BCS повторно — берём из portfolio или кэш без сети
        margin = None
        if isinstance(portfolio, dict) and isinstance(portfolio.get("margin"), dict):
            margin = portfolio["margin"]
        else:
            try:
                margin = self.margin_snapshot(tickers=self.watch_tickers or None, network=False)
            except Exception:
                margin = None

        return {
            "mode": mode_ui,
            "trading_mode": self.trading_mode,
            "connected": self.connected,
            "broker": (
                "bcs-real"
                if self.trading_mode == "real"
                else ("bcs-virtual" if self.trading_mode == "virtual" else None)
            ),
            "paper_available": paper_ok,
            "detail": self.detail or self._default_detail(),
            "token_configured": self.client.configured,
            "client_id": self.client.client_id,
            "ws_connected": self.feed.connected,
            "ws_error": self.feed.last_error,
            "watch_tickers": list(self.watch_tickers),
            "connected_at": self.connected_at,
            # virtual только в virtual-режиме; в real — null, чтобы UI не брал 1M
            "virtual": virt if mode == "virtual" else None,
            "portfolio": portfolio,
            "cash": _pf_cash(portfolio),
            "equity": _pf_equity(portfolio),
            "prices": prices,
            "margin": margin,
        }

    def _default_detail(self) -> str:
        if self.trading_mode == "real":
            return "Реальный режим БКС: заявки уходят брокеру"
        if self.trading_mode == "virtual":
            return "Виртуальный кэш: сделки локально, котировки из БКС WS (если есть токен)"
        if self.client.configured:
            return "Токен есть — выберите режим: виртуальный кэш или реальный БКС"
        return "Задайте BCS_REFRESH_TOKEN в админке или подключите виртуальный режим без токена"

    def connect(
        self,
        refresh_token: str | None = None,
        *,
        trading_mode: TradingMode = "real",
        virtual_cash: float = 1_000_000.0,
        watch_tickers: list[str] | None = None,
    ) -> dict[str, Any]:
        if trading_mode not in ("virtual", "real"):
            raise BcsError("trading_mode: virtual | real")

        if refresh_token:
            self.client.refresh_token = refresh_token.strip()
            # reload client_id from secrets
            from traider.broker.bcs.client import _resolve_secret

            self.client.client_id = _resolve_secret("BCS_CLIENT_ID") or self.client.client_id

        tickers = [
            t.strip().upper()
            for t in (watch_tickers or [])
            if isinstance(t, str) and t.strip()
        ]

        if trading_mode == "real":
            if not self.client.configured:
                raise BcsError(
                    "Реальный режим: нужен BCS_REFRESH_TOKEN (админка или тело запроса)."
                )
            self.client.ensure_access()
            pf = self.client.get_portfolio()
            self._portfolio_cache = pf if isinstance(pf, dict) else {"positions": pf}
            self._portfolio_at = time.time()
            pos_tickers = [p["ticker"] for p in parse_positions(self._portfolio_cache)]
            for t in pos_tickers:
                if t not in tickers:
                    tickers.append(t)
            self.detail = "Реальный БКС: портфель загружен, заявки live"
            self.market_data_only = False
        else:
            self.virtual.reset(float(virtual_cash))
            self.detail = (
                f"Виртуальный кэш {virtual_cash:,.0f} ₽"
                + (" · котировки БКС WS" if self.client.configured else " · без WS (нет токена)")
            )
            self.market_data_only = True
            # Не ждём BCS auth на connect: WS сам получит токен в фоне.
            # Раньше ensure_access + discounts force=True давали 10–30с зависания.

        self.trading_mode = trading_mode
        self.connected = True
        self.connected_at = time.time()
        if tickers:
            try:
                self.subscribe_order_book(tickers)
            except Exception as e:
                log.warning("subscribe on connect: %s", e)
        elif watch_tickers is not None:
            self.feed.stop()
            self.watch_tickers = []
        # Virtual: без блокирующего BCS (discounts/auth). Real: кэш или быстрый refresh.
        if trading_mode == "real":
            try:
                self.refresh_discounts(force=False)
            except Exception as e:
                log.warning("discounts on connect: %s", e)
        return self.status()

    def disconnect(self) -> dict[str, Any]:
        self.feed.stop()
        self.connected = False
        self.trading_mode = "offline"
        self.detail = "Отключено"
        self.watch_tickers = []
        return self.status()

    def refresh_portfolio(self, *, force: bool = False) -> dict[str, Any]:
        if not self.connected:
            raise BcsError("не подключено")
        if self.trading_mode == "virtual":
            summary = self.virtual.summary(self._last_prices())
            summary["margin"] = self.margin_snapshot(
                tickers=self.watch_tickers or None, network=False
            )
            return summary
        if not force and self._portfolio_cache and time.time() - self._portfolio_at < 2:
            summary = portfolio_summary(
                self._portfolio_cache, limits=getattr(self, "_limits_cache", None)
            )
            summary["margin"] = self.margin_snapshot(
                tickers=[p["ticker"] for p in (summary.get("positions") or [])]
                or self.watch_tickers
                or None,
                network=False,
            )
            return summary
        pf = self.client.get_portfolio()
        self._portfolio_cache = pf if isinstance(pf, dict) else {"positions": pf}
        self._portfolio_at = time.time()
        limits: dict[str, Any] | None = None
        try:
            lim = self.client.get_limits()
            if isinstance(lim, dict):
                limits = lim
                self._limits_cache = lim
        except Exception as e:
            log.warning("limits fetch failed: %s", e)
            limits = getattr(self, "_limits_cache", None)
        summary = portfolio_summary(self._portfolio_cache, limits=limits)
        summary["margin"] = self.margin_snapshot(
            tickers=[p["ticker"] for p in (summary.get("positions") or [])]
            or self.watch_tickers
            or None,
            network=bool(force),
        )
        return summary

    def refresh_discounts(self, *, force: bool = False) -> dict[str, float]:
        now = time.time()
        if not force and self._discounts_cache and now - self._discounts_at < 300:
            return dict(self._discounts_cache)
        # backoff после ошибки — не блокируем /status на 30с BCS
        fail_at = float(getattr(self, "_discounts_fail_at", 0.0) or 0.0)
        if not force and fail_at and now - fail_at < 90:
            return dict(self._discounts_cache)
        if not self.client.configured:
            return dict(self._discounts_cache)
        try:
            raw = self.client.get_instruments_discounts()
            self._discounts_raw = raw
            self._discounts_cache = parse_discounts_payload(raw)
            self._discounts_at = now
            self._discounts_fail_at = 0.0
        except Exception:
            self._discounts_fail_at = now
            raise
        return dict(self._discounts_cache)

    def margin_snapshot(
        self, tickers: list[str] | None = None, *, network: bool = True
    ) -> dict[str, Any]:
        if network:
            try:
                self.refresh_discounts(force=False)
            except Exception as e:
                log.warning("discounts refresh: %s", e)
        disc = dict(self._discounts_cache)
        summary = summarize_discounts(disc, tickers=tickers)
        summary["updated_at"] = self._discounts_at or None
        summary["source"] = "bcs" if disc else "empty"
        return summary

    def refresh_instruments(
        self, tickers: list[str], *, force: bool = False
    ) -> dict[str, dict[str, Any]]:
        """Кэш лотности/цен BCS instruments/by-tickers."""
        want = [t.strip().upper() for t in tickers if t and str(t).strip()]
        if not want or not self.client.configured:
            return {t: self._instruments_meta[t] for t in want if t in self._instruments_meta}
        stale = force or (time.time() - self._instruments_at > 300)
        missing = [t for t in want if t not in self._instruments_meta or stale]
        if missing:
            try:
                rows = self.client.get_instruments(missing)
                for row in rows:
                    meta = parse_instrument_meta(row) if isinstance(row, dict) else None
                    if meta:
                        self._instruments_meta[meta["ticker"]] = meta
                self._instruments_at = time.time()
            except Exception as e:
                log.warning("bcs instruments: %s", e)
        return {t: self._instruments_meta[t] for t in want if t in self._instruments_meta}

    def buyable(
        self,
        *,
        cash: float | None = None,
        tickers: list[str] | None = None,
        limit: int = 80,
    ) -> dict[str, Any]:
        """Акции, которые можно купить ≥1 лотом на свободный кэш.

        Источники (приоритет): BCS WS quotes → BCS instruments → MOEX ISS → local parquet.
        Лотность: BCS instruments, иначе MOEX LOTSIZE.
        """
        # 1) cash
        cash_v = cash
        if cash_v is None:
            try:
                if self.connected:
                    pf = self.refresh_portfolio(force=False)
                    cash_v = float(
                        pf.get("cash_free_rub")
                        or pf.get("cash")
                        or pf.get("buying_power")
                        or 0
                    )
            except Exception:
                cash_v = None
        if cash_v is None:
            cash_v = 0.0
        cash_v = float(max(0.0, cash_v))

        # 2) universe
        universe: list[str] = []
        if tickers:
            universe = [t.strip().upper() for t in tickers if t and str(t).strip()]
        else:
            try:
                self.refresh_discounts(force=False)
            except Exception:
                pass
            if self._discounts_cache:
                universe = sorted(self._discounts_cache.keys())
            elif self.watch_tickers:
                universe = list(self.watch_tickers)

        sources: dict[str, str] = {"cash": "portfolio" if cash is None else "param"}

        # 3) BCS instruments (lot + optional price)
        bcs_meta: dict[str, dict[str, Any]] = {}
        if self.client.configured and universe:
            bcs_meta = self.refresh_instruments(universe[:200], force=False)
            sources["lots"] = "bcs"
            sources["prices_bcs"] = "instruments"
        elif self.client.configured and not universe:
            # нет списка — подтянем дисконты как вселенную и снова
            try:
                self.refresh_discounts(force=True)
                universe = sorted(self._discounts_cache.keys())
                if universe:
                    bcs_meta = self.refresh_instruments(universe[:200], force=False)
                    sources["lots"] = "bcs"
            except Exception as e:
                log.warning("buyable universe: %s", e)

        # 4) live quotes from WS
        live_px = self._last_prices()
        if live_px:
            sources["prices_ws"] = "bcs_ws"

        # 5) MOEX board fallback for lot/price
        moex_map: dict[str, dict[str, Any]] = {}
        try:
            from traider.data.moex import fetch_tqbr_board_ref

            for row in fetch_tqbr_board_ref():
                moex_map[str(row["ticker"]).upper()] = row
            sources.setdefault("lots", "moex")
            sources["prices_moex"] = "iss"
        except Exception as e:
            log.warning("moex board fallback: %s", e)

        if not universe:
            universe = sorted(set(bcs_meta) | set(moex_map) | set(live_px))

        buyable: list[dict[str, Any]] = []
        skipped = 0
        skipped_lot: list[dict[str, Any]] = []
        for t in universe:
            meta = bcs_meta.get(t) or {}
            mox = moex_map.get(t) or {}
            # Лотность TQBR: MOEX LOTSIZE авторитетнее (часто 10/100/1000).
            # BCS lot=1 при реальном лоте 1000 давал бы ложную «доступность».
            bcs_lot = int(meta.get("lot") or 0)
            moex_lot = int(mox.get("lot") or 0)
            if moex_lot > 1:
                lot = moex_lot
                lot_src = "moex"
            elif bcs_lot > 1:
                lot = bcs_lot
                lot_src = "bcs"
            elif moex_lot >= 1:
                lot = max(1, moex_lot)
                lot_src = "moex"
            elif bcs_lot >= 1:
                lot = max(1, bcs_lot)
                lot_src = "bcs"
            else:
                lot = 1
                lot_src = "default"
            px = live_px.get(t)
            px_src = "bcs_ws" if px else None
            if px is None or px <= 0:
                px = meta.get("price")
                px_src = "bcs" if px else None
            if px is None or not (isinstance(px, (int, float)) and float(px) > 0):
                px = mox.get("last") or mox.get("prev")
                px_src = "moex" if px else None
            try:
                price = float(px) if px is not None else 0.0
            except (TypeError, ValueError):
                price = 0.0
            if price <= 0:
                skipped += 1
                continue
            # Мин. покупка = 1 биржевой лот (шт), не 1 акция.
            # Пример: 8₽ × 1000 шт = 8000₽ за лот.
            lot_cost = price * lot
            if lot_cost > cash_v + 1e-9:
                skipped += 1
                if len(skipped_lot) < 12:
                    skipped_lot.append(
                        {
                            "ticker": t,
                            "price": round(price, 6),
                            "lot": lot,
                            "lot_cost": round(lot_cost, 2),
                            "need_cash": round(lot_cost, 2),
                            "reason": "lot_cost > cash",
                        }
                    )
                continue
            max_lots = int(cash_v // lot_cost) if lot_cost > 0 else 0
            if max_lots < 1:
                skipped += 1
                continue
            buyable.append(
                {
                    "ticker": t,
                    "name": meta.get("name") or mox.get("name") or t,
                    "price": round(price, 6),
                    "lot": lot,
                    "shares_per_lot": lot,
                    "lot_cost": round(lot_cost, 2),
                    "max_lots": max_lots,
                    "max_shares": max_lots * lot,
                    "formula": f"{price:g}₽ × {lot} шт = {lot_cost:.2f}₽/лот",
                    "price_source": px_src or "unknown",
                    "lot_source": lot_src,
                }
            )

        buyable.sort(key=lambda x: (x["lot_cost"], x["ticker"]))
        if limit > 0:
            buyable = buyable[: int(limit)]

        return {
            "cash": round(cash_v, 2),
            "n": len(buyable),
            "skipped": skipped,
            "skipped_examples": skipped_lot,
            "universe_n": len(universe),
            "buyable": buyable,
            "sources": sources,
            "note": (
                "Минимум = 1 лот: price × lot_size ≤ кэш. "
                "Пример: 8₽×1000шт=8000₽. Лот: MOEX LOTSIZE / BCS."
            ),
        }

    def positions(self) -> list[dict[str, Any]]:
        if not self.connected:
            return []
        if self.trading_mode == "virtual":
            return self.virtual.positions(self._last_prices())
        try:
            return self.refresh_portfolio().get("positions") or []
        except Exception as e:
            log.warning("portfolio refresh failed: %s", e)
            return parse_positions(self._portfolio_cache)

    def subscribe_order_book(
        self,
        tickers: list[str],
        *,
        class_code: str = "TQBR",
        depth: int = 20,
    ) -> dict[str, Any]:
        if not self.connected:
            raise BcsError("не подключено")
        instruments = [
            {"ticker": t.strip().upper(), "classCode": class_code}
            for t in tickers
            if t and str(t).strip()
        ]
        if not instruments:
            raise BcsError("укажите тикеры")
        self.watch_tickers = [i["ticker"] for i in instruments]
        if self.orderbook_record_root:
            self.feed.record_root = self.orderbook_record_root
        if self.client.configured:
            try:
                self.feed.start(instruments, depth=depth, also_quotes=True)
            except Exception as e:
                log.warning("order book subscribe failed: %s", e)
                return {
                    "ok": False,
                    "detail": str(e),
                    "tickers": self.watch_tickers,
                }
        else:
            return {
                "ok": False,
                "detail": "Нет токена — стакан недоступен (вирт. сделки по ручной цене)",
                "tickers": self.watch_tickers,
            }
        return {
            "ok": True,
            "tickers": self.watch_tickers,
            "depth": depth,
            "ws": "wss://ws.broker.ru/trade-api-market-data-connector/api/v1/market-data/ws",
            "subscribe": {
                "subscribeType": 0,
                "dataType": 0,
                "depth": depth,
                "instruments": instruments,
            },
        }

    def order_books(self) -> dict[str, Any]:
        return {
            "connected": self.feed.connected,
            "error": self.feed.last_error,
            "books": self.feed.books(),
            "quotes": self.feed.quotes(),
        }

    def _last_prices(self) -> dict[str, float]:
        prices: dict[str, float] = {}
        for t, book in self.feed.books().items():
            bids = book.get("bids") or []
            asks = book.get("asks") or []
            bid = float(bids[0]["price"]) if bids else None
            ask = float(asks[0]["price"]) if asks else None
            if bid and ask:
                prices[t] = (bid + ask) / 2.0
            elif bid:
                prices[t] = bid
            elif ask:
                prices[t] = ask
        for t, q in self.feed.quotes().items():
            if t in prices:
                continue
            for key in ("last", "lastPrice", "price", "close"):
                if q.get(key) is not None:
                    try:
                        prices[t] = float(q[key])
                        break
                    except (TypeError, ValueError):
                        pass
            if t not in prices:
                bid = q.get("bid")
                offer = q.get("offer") or q.get("ask")
                try:
                    if bid is not None and offer is not None:
                        prices[t] = (float(bid) + float(offer)) / 2.0
                    elif bid is not None:
                        prices[t] = float(bid)
                    elif offer is not None:
                        prices[t] = float(offer)
                except (TypeError, ValueError):
                    pass
        return prices

    def _mark_price(self, ticker: str, side: str) -> float:
        t = ticker.upper()
        book = self.feed.book(t)
        if book:
            if side.lower() in ("buy", "long", "1"):
                asks = book.get("asks") or []
                if asks:
                    return float(asks[0]["price"])
            else:
                bids = book.get("bids") or []
                if bids:
                    return float(bids[0]["price"])
        prices = self._last_prices()
        if t in prices:
            return prices[t]
        raise BcsError(f"нет цены для {t} — дождитесь стакана или укажите price")

    def _resolve_lot(self, ticker: str) -> int:
        """Лотность: MOEX LOTSIZE приоритетнее BCS (часто BCS отдаёт 1)."""
        t = str(ticker or "").upper()
        moex_lot = 1
        try:
            from traider.data.moex import fetch_tqbr_board_ref

            for row in fetch_tqbr_board_ref():
                if str(row.get("ticker") or "").upper() == t:
                    moex_lot = max(1, int(row.get("lot") or 1))
                    break
        except Exception:
            pass
        bcs_lot = 1
        meta = self._instruments_meta.get(t)
        if meta and int(meta.get("lot") or 0) > 0:
            bcs_lot = int(meta["lot"])
        if moex_lot > 1:
            return moex_lot
        return max(1, bcs_lot)

    def place_order(
        self,
        *,
        ticker: str,
        side: str,
        quantity: int,
        order_type: str = "market",
        price: float | None = None,
        class_code: str = "TQBR",
        stop_loss: float | None = None,
        take_profit: float | None = None,
        leverage: float | None = None,
    ) -> dict[str, Any]:
        if not self.connected:
            raise BcsError("не подключено")

        lev = float(leverage) if leverage and float(leverage) >= 1 else 1.0
        # Лоты как в заявке; плечо — маржа (virtual) / метаданные (BCS).
        qty = max(1, int(quantity))

        bracket = {
            "stop_loss": float(stop_loss) if stop_loss else None,
            "take_profit": float(take_profit) if take_profit else None,
            "leverage": lev,
        }

        if self.trading_mode == "virtual":
            fill_px = float(price) if price and price > 0 else self._mark_price(ticker, side)
            # UI шлёт лоты; virtual считает штуки → умножаем на lot size (MOEX first)
            lot = self._resolve_lot(ticker)
            shares = max(1, int(qty)) * max(1, lot)
            entry = self.virtual.place(
                ticker=ticker,
                side=side,
                quantity=shares,
                price=fill_px,
                leverage=lev,
            )
            entry.update(bracket)
            entry["requested_lots"] = int(quantity)
            entry["filled_lots"] = qty
            entry["lot"] = lot
            self._register_bracket(ticker, side, fill_px, bracket)
            self.last_orders.insert(0, entry)
            self.last_orders = self.last_orders[:50]
            return entry

        # real BCS — размер заявки = лоты; плечо только в метаданных (маржа на стороне брокера)
        side_i = SIDE_BUY if side.lower() in ("buy", "long", "1") else SIDE_SELL
        type_i = ORDER_LIMIT if order_type.lower() in ("limit", "2") else ORDER_MARKET
        if type_i == ORDER_LIMIT and (price is None or float(price) <= 0):
            raise BcsError("для лимитной заявки укажите price")
        res = self.client.create_order(
            side=side_i,
            order_type=type_i,
            quantity=int(qty),
            ticker=ticker,
            class_code=class_code,
            price=price,
        )
        entry = {
            "ticker": ticker.upper(),
            "side": "buy" if side_i == SIDE_BUY else "sell",
            "quantity": int(qty),
            "requested_lots": int(quantity),
            "order_type": "limit" if type_i == ORDER_LIMIT else "market",
            "price": price,
            "result": res,
            "source": "bcs",
            "ts": time.time(),
            **bracket,
            "note": "Плечо/SL/TP — метаданные; маржа и стопы — в кабинете БКС",
        }
        fill_px = float(price) if price and price > 0 else None
        try:
            fill_px = fill_px or self._mark_price(ticker, side)
        except Exception:
            pass
        if fill_px:
            self._register_bracket(ticker, side, fill_px, bracket)
        self.last_orders.insert(0, entry)
        self.last_orders = self.last_orders[:50]
        return entry

    def _register_bracket(
        self,
        ticker: str,
        side: str,
        entry_px: float,
        bracket: dict[str, Any],
    ) -> None:
        sl = bracket.get("stop_loss")
        tp = bracket.get("take_profit")
        if not sl and not tp:
            return
        if not hasattr(self, "brackets"):
            self.brackets: list[dict[str, Any]] = []
        self.brackets.append(
            {
                "ticker": ticker.upper(),
                "side": side.lower(),
                "entry": float(entry_px),
                "stop_loss": float(sl) if sl else None,
                "take_profit": float(tp) if tp else None,
                "leverage": bracket.get("leverage") or 1.0,
                "ts": time.time(),
                "active": True,
            }
        )
        self.brackets = self.brackets[-100:]

    def close_position(
        self,
        ticker: str,
        *,
        quantity: int | None = None,
        price: float | None = None,
    ) -> dict[str, Any]:
        """Закрыть (или уменьшить) long-позицию рыночной продажей.

        virtual.positions() отдаёт штуки; place_order ждёт лоты — конвертируем.
        """
        t = ticker.strip().upper()
        if not t:
            raise BcsError("укажите тикер")
        pos = next((p for p in self.positions() if str(p.get("ticker", "")).upper() == t), None)
        if not pos:
            raise BcsError(f"нет позиции по {t}")
        have = int(abs(float(pos.get("quantity") or 0)))
        if have <= 0:
            raise BcsError(f"у позиции {t} нет количества для закрытия")

        if self.trading_mode == "virtual":
            lot = self._resolve_lot(t)
            have_lots = max(1, have // max(1, lot)) if have >= lot else 1
            # quantity с API — лоты (если передали); иначе закрыть всё
            lots = have_lots if quantity is None else min(have_lots, max(1, int(quantity)))
            return self.place_order(
                ticker=t,
                side="sell",
                quantity=lots,
                order_type="market",
                price=price,
            )

        # BCS: quantity уже в лотах
        qty = have if quantity is None else min(have, max(1, int(quantity)))
        return self.place_order(
            ticker=t,
            side="sell",
            quantity=qty,
            order_type="market",
            price=price,
        )

    def reset_virtual(self, cash: float | None = None) -> dict[str, Any]:
        if self.trading_mode != "virtual":
            raise BcsError("сброс доступен только в виртуальном режиме")
        if not self.connected:
            raise BcsError("не подключено")
        amount = float(cash) if cash and cash > 0 else float(self.virtual.initial_cash)
        self.virtual.reset(amount)
        self.last_orders = []
        self.detail = f"Виртуальный портфель сброшен · {amount:,.0f} ₽"
        return self.status()


def get_live_session() -> BcsLiveSession:
    global _SESSION
    with _lock:
        if _SESSION is None:
            _SESSION = BcsLiveSession()
        return _SESSION
