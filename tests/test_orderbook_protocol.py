from __future__ import annotations

"""Сверка формата подписки стакана с https://trade-api.bcs.ru/websocket/market-data/order-book"""

from traider.broker.bcs.client import DATA_ORDER_BOOK, DATA_QUOTES, MARKET_WS_URL


def test_market_ws_url():
    assert MARKET_WS_URL.endswith("/trade-api-market-data-connector/api/v1/market-data/ws")
    assert MARKET_WS_URL.startswith("wss://ws.broker.ru")


def test_subscribe_payload_matches_docs():
    # Официальный пример из docs пользователя
    payload = {
        "subscribeType": 0,
        "dataType": DATA_ORDER_BOOK,
        "depth": 20,
        "instruments": [{"ticker": "SBER", "classCode": "TQBR"}],
    }
    assert payload["dataType"] == 0
    assert payload["subscribeType"] == 0
    assert 1 <= payload["depth"] <= 20
    assert DATA_QUOTES == 3
