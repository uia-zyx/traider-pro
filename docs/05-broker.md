# Broker: Sim и Live (БКС)

## Зачем

Чтобы симулятор **имитировал live-брокера**, исполнение вынесено в контракт `Broker`. Live-подключение — БКС Trade API.

## Интерфейс `Broker`

```python
class Broker(ABC):
    def reset(self, cash: float) -> None: ...
    def equity(self, prices: np.ndarray) -> float: ...
    def weights(self, prices: np.ndarray) -> np.ndarray: ...
    def rebalance_to_weights(
        self, target_weights: np.ndarray, fill_prices: np.ndarray
    ) -> RebalanceResult: ...
```

## `SimBroker`

Файл: `traider/broker/sim.py` — исполнение с задержкой 1 бар, fee 0.03%×2, slippage.

## Live: БКС Trade API

Сверка с:

- официальная дока: https://trade-api.bcs.ru (в т.ч. `/websocket/market-data/order-book`)
- PDF: https://cdn.bcs.ru/static/bcs/files/trade-api-docs.pdf
- обёртка: https://github.com/cia76/BCSPy

Код: `traider/broker/bcs/` (свой тонкий клиент, без зависимости от BCSPy/keyring — удобнее в Docker).

### Хосты

| | URL |
|---|---|
| HTTP | `https://be.broker.ru` |
| WS | `wss://ws.broker.ru` |
| Auth | `…/trade-api-keycloak/realms/tradeapi/protocol/openid-connect/token` |
| Portfolio | `…/trade-api-bff-portfolio/api/v1/portfolio` |
| Orders | `…/trade-api-bff-operations/api/v1/orders` |
| Market WS | `…/trade-api-market-data-connector/api/v1/market-data/ws` |

### Стакан (order book)

Подписка (как в docs):

```json
{
  "subscribeType": 0,
  "dataType": 0,
  "depth": 20,
  "instruments": [{ "ticker": "SBER", "classCode": "TQBR" }]
}
```

`dataType`: `0` стакан, `1` свеча, `2` сделки, `3` котировки (как в BCSPy).

### Env

```bash
BCS_REFRESH_TOKEN=...      # из веб «БКС Мир инвестиций → Токены API»
BCS_CLIENT_ID=trade-api-write   # или trade-api-read
```

Тикеры стакана задаются в UI (`watch_tickers` / подписка), не через env.

### API UI

- `POST /api/live/connect` `{ "token": "..."? }`
- `POST /api/live/disconnect`
- `GET  /api/live/status|positions|portfolio|orderbook|orders`
- `POST /api/live/subscribe` `{ "tickers": ["SBER"], "depth": 20 }`
- `POST /api/live/orders` `{ "ticker","side","quantity","order_type" }`

Нужен пакет `websockets` (`pip install 'traider[api]'` или `traider[bcs]`).
