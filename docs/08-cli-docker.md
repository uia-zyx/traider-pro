# CLI и Docker

## CLI (`traider`)

Устанавливается entrypoint из `pyproject.toml`.

### train

```bash
traider train -c configs/train_default.json
traider train -c configs/train_short.json
traider train --tickers SBER,YDEX,LKOH,MTLR --training-time 30m
traider train --tickers SBER,GAZP --timesteps 200000 --force-data
```

| Флаг | Описание |
|---|---|
| `-c / --config` | JSON job |
| `--tickers` | CSV тикеров (если нет config) |
| `--training-time` | `30m` / `2h` / `120000` |
| `--timesteps` | явное число steps |
| `--force-data` | пересобрать датасет |

### eval

```bash
traider eval --split sim
traider eval -c configs/train_short.json --split val
```

### status

```bash
traider status
```

## Docker Compose

Два файла:

| Файл | Сервисы |
|---|---|
| `docker-compose.train.yml` | `trainer`, `sim` (CLI / GPU) |
| `docker-compose.web.yml` | `api`, `ui` (REST + Vue) |

### Train / sim

| Service | Команда | Профиль |
|---|---|---|
| `trainer` | `traider train` | default |
| `sim` | `traider eval --split sim` | `sim` |

```bash
docker compose -f docker-compose.train.yml build
docker compose -f docker-compose.train.yml run --rm trainer traider train -c configs/train_short.json
docker compose -f docker-compose.train.yml --profile sim run --rm sim
```

### API / UI

```bash
docker compose -f docker-compose.web.yml up
```

Образ train/api: `traider:latest` (Python 3.11 + torch cu132 + `pip install -e .`).

## Типичный цикл

```bash
# 1. короткий прогон
docker compose -f docker-compose.train.yml run --rm trainer traider train -c configs/train_short.json

# 2. симуляция отдельным контейнером
docker compose -f docker-compose.train.yml --profile sim run --rm sim

# 3. полный job из JSON
docker compose -f docker-compose.train.yml run --rm trainer traider train -c configs/train_default.json
```
