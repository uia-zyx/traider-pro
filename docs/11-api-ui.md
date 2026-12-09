# HTTP API и UI

Интерфейс использует API с тем же origin под `/api`. При штатном запуске nginx раздаёт собранный UI и проксирует запросы в FastAPI. [Быстрый старт](02-quickstart.md)

| Задача | Маршруты |
| --- | --- |
| Health и схема | `GET /api/health`, `GET /api/docs`, `GET /api/openapi.json` |
| Обучение | `GET /api/training/algorithms` |
| Задания | `POST /api/jobs`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/stop` |
| Журнал и результаты | `GET /api/jobs/{id}/events` (SSE), `GET /api/jobs/{id}/result` |
| Данные MOEX | `GET /api/data/tickers`, `GET /api/data/{ticker}/ohlc`, `POST /api/data/fetch` |
| Публичные рынки | `GET /api/markets/providers`, `GET /api/markets/candles` |
| Модели и симуляции | `GET /api/models`, `GET /api/sims`, `GET /api/models/rl/leaderboard` |
| Статус торговли | `GET /api/live/status` |

API хранит конфигурацию, журнал и результат в каталоге задачи под `API_JOBS_DIR`. При занятом слоте новой тяжёлой задаче возвращается HTTP 409. Идентификаторы моделей и указатели разрешаются внутри `CHECKPOINT_DIR`. Конфигурации портфеля загружаются из `configs/`, а выходы бэктеста привязаны к корневому каталогу журналов. Прямой вызов CLI поддерживает пользовательские пути.

Настройки подключения берутся из [.env.example](../.env.example). Для Compose задайте `LLM_API_KEY` в окружении или положите ключ в `configs/llm.key`. Схема OpenAPI перечисляет актуальные маршруты и типы запросов.
