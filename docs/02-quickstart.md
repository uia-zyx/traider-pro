# Быстрый старт

Из корня репозитория запустите CPU-сборку веб-приложения.

```bash
docker build -t traider:latest .
docker compose -f docker-compose.web.yml --profile build run --rm web-build
docker compose -f docker-compose.web.yml up -d
```

Интерфейс доступен на `http://localhost:38417`. Проверьте API через `curl --fail http://localhost:29173/api/health`.

В разделе «Данные» загрузите историю MOEX или подготовьте [локальный архив свечей](07-data.md). Откройте `/lab` для Alpha и NoteTorch, `/rl` для отдельных RL-политик или `/compare` для сравнения базовых и обучаемых подходов.

## Запуск без Docker

Нужны Python 3.11+ и Node.js 22.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[alpha,api,rl,dev]'
python -m uvicorn traider.api.app:app --port 29173
```

Во втором терминале:

```bash
cd apps/web
npm ci
npm run dev
```

Настройки лежат в `configs/`. Свечи и признаки сохраняются в `data/`, модели в `checkpoints/`, отчёты и журналы в `logs/`. При локальном запуске для каждого исследования можно задать свои каталоги через переменные из [.env.example](../.env.example).
