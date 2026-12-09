# API + Web UI

Design: [2026-11-07-api-web-ui-design.md](superpowers/specs/2026-11-07-api-web-ui-design.md)

## Запуск

Нужен уже собранный образ `traider:latest` (без rebuild) и собранный UI (`apps/web/dist`).

```bash
# один раз (нужен npm/registry): собрать статику
docker run --rm -v "%CD%/apps/web:/app" -w /app node:22-alpine sh -c "npm ci && npm run build"

# рантайм без интернета: nginx раздаёт dist, /api проксируется на api
docker compose -f docker-compose.web.yml up
```

| Сервис | URL |
|--------|-----|
| UI (офлайн к внешней сети) | http://localhost:38417 |
| API напрямую | http://localhost:29173/api/health |

UI ходит в API через same-origin `/api` (nginx) — Google Fonts и npm в рантайме не нужны.

Entrypoint `scripts/api-entrypoint.sh` ставит FastAPI/uvicorn/optuna в существующий venv при первом старте (нужен доступ к PyPI один раз).

## Эндпоинты

- `GET /api/health`
- `POST/GET /api/jobs`, `POST /api/jobs/{id}/stop`, `GET /api/jobs/{id}/events` (SSE)
- `GET /api/data/tickers`, `GET /api/data/{ticker}/ohlc`, `POST /api/data/upload`, `POST /api/data/fetch`
- `GET /api/models`, `GET/DELETE /api/models/by-id?id=...`, `GET /api/models/by-id/metrics?id=...`
- `GET /api/live/status`, `POST /api/live/connect` → 501

Jobs: один GPU subprocess (`traider train|eval`). Конфликт → HTTP 409.

## UI

Vue 3 + TS + Tailwind + glass-тема + lucide + lightweight-charts (бандл в `dist`).

Страницы: Train, Sim, Models, Data, Live (template). Темы: `blue` / `dark` (glass).

Офлайн: системные шрифты, без CDN; compose `ui` = `nginx:alpine` + `apps/web/dist`.
