from __future__ import annotations

import logging
import os
import time
import uuid
from typing import Any

import requests

log = logging.getLogger("traider.bcs")

# Официальные хосты (сверка с trade-api.bcs.ru и BCSPy)
HTTP_SERVER = "https://be.broker.ru"
WS_SERVER = "wss://ws.broker.ru"
TOKEN_URL = f"{HTTP_SERVER}/trade-api-keycloak/realms/tradeapi/protocol/openid-connect/token"
PORTFOLIO_URL = f"{HTTP_SERVER}/trade-api-bff-portfolio/api/v1/portfolio"
LIMITS_URL = f"{HTTP_SERVER}/trade-api-bff-limit/api/v1/limits"
ORDERS_URL = f"{HTTP_SERVER}/trade-api-bff-operations/api/v1/orders"
INSTRUMENTS_URL = f"{HTTP_SERVER}/trade-api-information-service/api/v1/instruments/by-tickers"
DISCOUNTS_URL = (
    f"{HTTP_SERVER}/trade-api-bff-marginal-indicators/api/v1/instruments-discounts"
)
MARKET_WS_URL = f"{WS_SERVER}/trade-api-market-data-connector/api/v1/market-data/ws"
PORTFOLIO_WS_URL = f"{WS_SERVER}/trade-api-bff-portfolio/api/v1/portfolio/ws"
MARGINAL_WS_URL = (
    f"{WS_SERVER}/trade-api-bff-marginal-indicators/api/v1/marginal-indicators/ws"
)

# dataType для market-data/ws (офиц. docs + BCSPy)
DATA_ORDER_BOOK = 0
DATA_LAST_CANDLE = 1
DATA_TRADES = 2
DATA_QUOTES = 3

SIDE_BUY = 1
SIDE_SELL = 2
ORDER_MARKET = 1
ORDER_LIMIT = 2


class BcsError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None, payload: Any = None):
        super().__init__(message)
        self.status = status
        self.payload = payload


class BcsClient:
    """Тонкий клиент БКС Trade API (auth / portfolio / orders / instruments).

    Совпадает с https://trade-api.bcs.ru и BCSPy (cia76/BCSPy).
    Токен: env BCS_REFRESH_TOKEN или аргумент refresh_token.
    """

    def __init__(
        self,
        refresh_token: str | None = None,
        *,
        client_id: str | None = None,
        timeout: float = 10.0,
    ):
        self.refresh_token = (refresh_token or _resolve_secret("BCS_REFRESH_TOKEN") or _resolve_secret("BCS_TOKEN") or "").strip()
        self.client_id = (
            client_id or _resolve_secret("BCS_CLIENT_ID") or "trade-api-write"
        ).strip()
        self.timeout = float(timeout)
        self.access_token: str | None = None
        self._access_expires_at = 0.0
        self._session = requests.Session()

    @property
    def configured(self) -> bool:
        return bool(self.refresh_token)

    def ensure_access(self) -> str:
        if not self.refresh_token:
            raise BcsError(
                "Нет BCS refresh-токена. Задайте BCS_REFRESH_TOKEN "
                "(веб БКС Мир инвестиций → Токены API)."
            )
        now = time.time()
        if self.access_token and now < self._access_expires_at - 60:
            return self.access_token
        resp = self._session.post(
            TOKEN_URL,
            data={
                "client_id": self.client_id,
                "grant_type": "refresh_token",
                "refresh_token": self.refresh_token,
            },
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            raise BcsError(
                f"Ошибка получения access-токена: HTTP {resp.status_code}",
                status=resp.status_code,
                payload=_safe_json(resp),
            )
        data = resp.json()
        self.access_token = str(data["access_token"])
        expires = int(data.get("expires_in") or 86400)
        self._access_expires_at = now + expires
        # BCS может ротировать refresh_token
        if data.get("refresh_token"):
            self.refresh_token = str(data["refresh_token"])
        return self.access_token

    def auth_header(self) -> dict[str, str]:
        token = self.ensure_access()
        return {"Authorization": f"Bearer {token}"}

    def get_portfolio(self) -> dict[str, Any]:
        return self._get(PORTFOLIO_URL)

    def get_limits(self) -> dict[str, Any]:
        return self._get(LIMITS_URL)

    def get_instruments_discounts(self) -> list[dict[str, Any]]:
        """Маржинальные дисконты инструментов (discountLong)."""
        data = self._get(DISCOUNTS_URL)
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
        if isinstance(data, dict):
            for key in ("instruments", "discounts", "data", "items"):
                block = data.get(key)
                if isinstance(block, list):
                    return [x for x in block if isinstance(x, dict)]
        return []

    def get_instruments(self, tickers: list[str]) -> Any:
        clean = [t.strip().upper() for t in tickers if t and str(t).strip()]
        if not clean:
            return []
        # BCS принимает пачки; режем на чанки
        out: list[dict[str, Any]] = []
        for i in range(0, len(clean), 40):
            chunk = clean[i : i + 40]
            data = self._post(INSTRUMENTS_URL, {"tickers": chunk})
            out.extend(normalize_instruments_payload(data))
        return out

    def create_order(
        self,
        *,
        side: int,
        order_type: int,
        quantity: int,
        ticker: str,
        class_code: str = "TQBR",
        price: float | None = None,
        client_order_id: str | None = None,
    ) -> dict[str, Any]:
        if quantity <= 0:
            raise BcsError("quantity должен быть > 0")
        body: dict[str, Any] = {
            "clientOrderId": client_order_id or str(uuid.uuid4()),
            "side": int(side),
            "orderType": int(order_type),
            "orderQuantity": int(quantity),
            "ticker": ticker.upper(),
            "classCode": class_code,
        }
        if order_type == ORDER_LIMIT:
            if price is None or float(price) <= 0:
                raise BcsError("для лимитной заявки нужна price > 0")
            body["price"] = float(price)
        return self._post(ORDERS_URL, body)

    def cancel_order(self, original_client_order_id: str) -> dict[str, Any]:
        return self._post(
            f"{ORDERS_URL}/{original_client_order_id}/cancel",
            {"clientOrderId": str(uuid.uuid4())},
        )

    def get_order(self, original_client_order_id: str) -> dict[str, Any]:
        return self._get(f"{ORDERS_URL}/{original_client_order_id}")

    def _get(self, url: str, params: dict | None = None) -> Any:
        resp = self._session.get(
            url, headers=self.auth_header(), params=params, timeout=self.timeout
        )
        return self._parse(resp)

    def _post(self, url: str, body: dict[str, Any]) -> Any:
        resp = self._session.post(
            url, headers=self.auth_header(), json=body, timeout=self.timeout
        )
        return self._parse(resp)

    @staticmethod
    def _parse(resp: requests.Response) -> Any:
        data = _safe_json(resp)
        if resp.status_code >= 400:
            msg = None
            if isinstance(data, dict):
                msg = data.get("message") or data.get("detail") or data.get("error")
                errs = data.get("errors")
                if not msg and isinstance(errs, list) and errs:
                    msg = errs[0].get("message") if isinstance(errs[0], dict) else str(errs[0])
            raise BcsError(
                msg or f"BCS HTTP {resp.status_code}",
                status=resp.status_code,
                payload=data,
            )
        return data


def _safe_json(resp: requests.Response) -> Any:
    try:
        return resp.json()
    except Exception:
        return {"raw": resp.text[:500]}


def _f(v: Any) -> float | None:
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if x != x:  # NaN
        return None
    return x


def normalize_instruments_payload(raw: Any) -> list[dict[str, Any]]:
    """Ответ by-tickers → список dict."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    if isinstance(raw, dict):
        for key in ("instruments", "data", "items", "securities", "result"):
            block = raw.get(key)
            if isinstance(block, list):
                return [x for x in block if isinstance(x, dict)]
        # одиночный инструмент
        if raw.get("ticker") or raw.get("secCode") or raw.get("symbol"):
            return [raw]
    return []


def _dig_lot(row: dict[str, Any]) -> int | None:
    """Ищет размер лота в плоских и вложенных полях BCS."""
    keys = (
        "lotSize",
        "lot",
        "lot_size",
        "tradingLot",
        "minLot",
        "lotsize",
        "LotSize",
        "qtyLot",
        "quantityLot",
    )
    candidates: list[Any] = []
    for k in keys:
        if k in row:
            candidates.append(row.get(k))
    for nest_key in ("tradingParams", "params", "instrument", "security", "info", "data"):
        nest = row.get(nest_key)
        if isinstance(nest, dict):
            for k in keys:
                if k in nest:
                    candidates.append(nest.get(k))
    for raw in candidates:
        try:
            lot = int(float(raw))
            if lot >= 1:
                return lot
        except (TypeError, ValueError):
            continue
    return None


def parse_instrument_meta(row: dict[str, Any]) -> dict[str, Any] | None:
    """Лот / цена / имя из BCS instrument.

    Важно: на TQBR лот часто 10/100/1000 шт. Цена 8₽ при лоте 1000
    значит минимальная покупка = 8000₽, а не 8₽.
    """
    t = str(
        row.get("ticker")
        or row.get("secCode")
        or row.get("symbol")
        or row.get("code")
        or ""
    ).upper()
    if not t:
        return None
    lot = _dig_lot(row) or 1
    price = (
        _f(row.get("lastPrice"))
        or _f(row.get("last"))
        or _f(row.get("price"))
        or _f(row.get("close"))
        or _f(row.get("prevClose"))
        or _f(row.get("previousClose"))
        or _f(row.get("prevPrice"))
    )
    name = str(
        row.get("displayName")
        or row.get("shortName")
        or row.get("name")
        or row.get("fullName")
        or t
    )
    class_code = str(row.get("classCode") or row.get("board") or "TQBR")
    return {
        "ticker": t,
        "lot": lot,
        "price": price,
        "name": name,
        "class_code": class_code,
        "source": "bcs",
        "raw_keys": sorted(row.keys())[:24],
    }


_CASH_TICKERS = frozenset({"RUB", "USD", "EUR", "CNY", "GBP", "HKD", "CHF"})


def _extract_raw_positions(portfolio: dict[str, Any] | list | None) -> list[dict[str, Any]]:
    if portfolio is None:
        return []
    raw: Any = portfolio
    if isinstance(portfolio, dict):
        raw = (
            portfolio.get("positions")
            or portfolio.get("data")
            or portfolio.get("items")
            or []
        )
        if isinstance(raw, dict):
            raw = raw.get("positions") or raw.get("items") or []
    if not isinstance(raw, list):
        return []
    return [p for p in raw if isinstance(p, dict)]


def _norm_position(p: dict[str, Any]) -> dict[str, Any] | None:
    ticker = str(p.get("ticker") or "").upper()
    if not ticker:
        return None
    qty = float(p.get("quantity") or 0)
    if abs(qty) < 1e-12:
        return None
    share = p.get("portfolioShare")
    weight = float(share) / 100.0 if share is not None else None
    currency = str(p.get("currency") or ticker if ticker in _CASH_TICKERS else "RUB").upper()
    is_cash = ticker in _CASH_TICKERS or bool(p.get("isCurrency") or p.get("isMoney"))
    return {
        "ticker": ticker,
        "quantity": qty,
        "locked": float(p.get("locked") or 0),
        "current_price": _f(p.get("currentPrice")),
        "balance_price": _f(p.get("balancePrice")),
        "current_value_rub": _f(p.get("currentValueRub") or p.get("currentValue")),
        "unrealized_pl": _f(p.get("unrealizedPL")),
        "weight": round(weight, 4) if weight is not None else None,
        "side": "long" if qty > 0 else "short",
        "board": p.get("board") or p.get("classCode") or ("CETS" if is_cash else "TQBR"),
        "currency": currency,
        "display_name": p.get("displayName") or ticker,
        "is_cash": is_cash,
        "source": "bcs",
    }


def parse_positions(portfolio: dict[str, Any] | list | None) -> list[dict[str, Any]]:
    """Нормализация позиций из GET /portfolio (без дублей, без кэша)."""
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for p in _extract_raw_positions(portfolio):
        row = _norm_position(p)
        if row is None or row.get("is_cash"):
            continue
        key = (row["ticker"], row["board"], round(float(row["quantity"]), 8))
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def parse_cash_balances(portfolio: dict[str, Any] | list | None) -> list[dict[str, Any]]:
    """Денежные остатки (RUB/USD/…) — по одному на валюту (без дублей BCS)."""
    by_ccy: dict[str, dict[str, Any]] = {}
    for p in _extract_raw_positions(portfolio):
        row = _norm_position(p)
        if row is None or not row.get("is_cash"):
            continue
        ccy = str(row.get("currency") or row["ticker"]).upper()
        # Берём первую запись по валюте — API иногда отдаёт RUB несколько раз
        if ccy in by_ccy:
            continue
        by_ccy[ccy] = {
            "currency": ccy,
            "ticker": row["ticker"],
            "quantity": float(row["quantity"]),
            "locked": float(row.get("locked") or 0),
            "free": float(row["quantity"]) - float(row.get("locked") or 0),
            "value_rub": float(row.get("current_value_rub") or row["quantity"] or 0),
            "display_name": row.get("display_name") or ccy,
            "source": "bcs",
        }
    # Доп. поля верхнего уровня портфеля (если есть)
    if isinstance(portfolio, dict):
        for key in ("money", "balances", "currencies", "cash"):
            block = portfolio.get(key)
            if not isinstance(block, list):
                continue
            for m in block:
                if not isinstance(m, dict):
                    continue
                ccy = str(m.get("currency") or m.get("ticker") or "").upper()
                if not ccy or ccy in by_ccy:
                    continue
                qty = float(m.get("quantity") or m.get("amount") or m.get("value") or 0)
                locked = float(m.get("locked") or 0)
                by_ccy[ccy] = {
                    "currency": ccy,
                    "ticker": ccy,
                    "quantity": qty,
                    "locked": locked,
                    "free": qty - locked,
                    "value_rub": float(m.get("valueRub") or m.get("currentValueRub") or qty),
                    "display_name": ccy,
                    "source": "bcs",
                }
    return list(by_ccy.values())


def _qty_value(q: Any) -> float:
    if isinstance(q, dict):
        return float(q.get("value") or 0)
    try:
        return float(q or 0)
    except (TypeError, ValueError):
        return 0.0


def merge_limits_cash(
    cash_balances: list[dict[str, Any]], limits: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """Дополняет кэш из limits.moneyLimits (по валюте + бирже)."""
    if not isinstance(limits, dict):
        return cash_balances
    money = limits.get("moneyLimits") or limits.get("money_limits") or []
    if not isinstance(money, list):
        return cash_balances
    by_key = {
        (str(c.get("currency")), str(c.get("exchange") or "")): c for c in cash_balances
    }
    # если старые записи без exchange — индексируем только по валюте
    by_ccy = {str(c.get("currency")): c for c in cash_balances}
    for m in money:
        if not isinstance(m, dict):
            continue
        ccy = str(m.get("currencyCode") or m.get("currency") or "").upper()
        if not ccy:
            continue
        exch = str(m.get("exchange") or "")
        qty = _qty_value(m.get("quantity"))
        locked = float(m.get("locked") or 0)
        row = {
            "currency": ccy,
            "ticker": ccy,
            "exchange": exch or None,
            "quantity": qty,
            "locked": locked,
            "free": qty - locked,
            "value_rub": qty if ccy == "RUB" else qty,  # FX без курса — показываем номинал
            "display_name": f"{ccy}" + (f" · {exch}" if exch else ""),
            "source": "bcs-limits",
        }
        key = (ccy, exch)
        if key in by_key:
            by_key[key].update(row)
        elif ccy in by_ccy and not exch:
            by_ccy[ccy].update(row)
        else:
            cash_balances.append(row)
            by_key[key] = row
            by_ccy.setdefault(ccy, row)
    return cash_balances


def portfolio_summary(
    portfolio: dict[str, Any] | None,
    *,
    limits: dict[str, Any] | None = None,
) -> dict[str, Any]:
    positions = parse_positions(portfolio)
    cash_balances = merge_limits_cash(parse_cash_balances(portfolio), limits)

    rub_rows = [c for c in cash_balances if c.get("currency") == "RUB"]
    # Суммируем RUB по биржам без двойного счёта одинаковых qty из portfolio+limits
    seen_rub: set[tuple[float, float]] = set()
    cash_rub = 0.0
    cash_locked_rub = 0.0
    for c in rub_rows:
        sig = (round(float(c.get("quantity") or 0), 4), round(float(c.get("locked") or 0), 4))
        if sig in seen_rub:
            continue
        seen_rub.add(sig)
        cash_rub += float(c.get("quantity") or 0)
        cash_locked_rub += float(c.get("locked") or 0)
    if not rub_rows:
        cash_rub = 0.0
        cash_locked_rub = 0.0
    # Если portfolio и limits дали один и тот же 492.61 дважды с разным exchange —
    # берём max по валюте RUB (типичный случай одного счёта)
    if rub_rows:
        cash_rub = max(float(c.get("quantity") or 0) for c in rub_rows)
        cash_locked_rub = max(float(c.get("locked") or 0) for c in rub_rows)
    cash_free_rub = cash_rub - cash_locked_rub

    securities_value = sum(float(p.get("current_value_rub") or 0) for p in positions)
    unrealized = sum(float(p.get("unrealized_pl") or 0) for p in positions)
    # Капитал = бумаги + кэш RUB (другие валюты показываем отдельно, без кривого FX)
    equity = securities_value + cash_rub

    buying_power = cash_free_rub
    if isinstance(limits, dict):
        for k in (
            "buyingPower",
            "buying_power",
            "freeMoney",
            "free_money",
            "available",
        ):
            if limits.get(k) is not None:
                buying_power = _f(limits.get(k)) or buying_power
                break

    depo = []
    if isinstance(limits, dict) and isinstance(limits.get("depoLimit"), list):
        for d in limits["depoLimit"]:
            if not isinstance(d, dict):
                continue
            q = _qty_value(d.get("quantity"))
            if abs(q) < 1e-12:
                continue
            depo.append(
                {
                    "ticker": str(d.get("ticker") or "").upper(),
                    "board": d.get("classCode") or d.get("board"),
                    "exchange": d.get("exchange"),
                    "quantity": q,
                    "locked_buy": float(d.get("lockedBuyQuantity") or 0),
                    "locked_sell": float(d.get("lockedSellQuantity") or 0),
                    "instrument_type": d.get("instrumentType"),
                    "average_price": _f(d.get("averagePrice")),
                }
            )

    return {
        "cash": round(cash_free_rub, 2),
        "cash_rub": round(cash_rub, 2),
        "cash_free_rub": round(cash_free_rub, 2),
        "cash_locked_rub": round(cash_locked_rub, 2),
        "cash_balances": cash_balances,
        "securities_value_rub": round(securities_value, 2),
        "equity_rub": round(equity, 2),
        "equity": round(equity, 2),
        "unrealized_pl": round(unrealized, 2),
        "positions_count": len(positions),
        "positions": positions,
        "depo_limits": depo,
        "buying_power": round(float(buying_power), 2) if buying_power is not None else None,
        "limits": limits,
    }


def _resolve_secret(name: str) -> str:
    env = os.environ.get(name)
    if env is not None and str(env).strip():
        return str(env).strip()
    try:
        from traider.api.secrets_store import get_secret

        return get_secret(name, "")
    except Exception:
        return ""
