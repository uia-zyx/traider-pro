# Быстрый старт

## Установка (локально)

```bash
pip install -e .
```

Нужны Python ≥ 3.11, PyTorch (для SB3), GPU опционален (`MlpPolicy` на CPU).

## Docker

```bash
docker compose -f docker-compose.train.yml build
docker compose -f docker-compose.train.yml run --rm trainer traider train -c configs/train_short.json
docker compose -f docker-compose.train.yml --profile sim run --rm sim
```

Тома: `traider/`, `configs/`, `data/`, `checkpoints/`, `logs/`.

## Минимальный Python-скрипт

```python
from traider import Trainer, load_training_job

job = load_training_job("configs/train_short.json")
trainer = Trainer(job.config)
trainer.prepare()
result = trainer.fit(timesteps=job.timesteps)
print(result)
print(trainer.evaluate("sim"))
```

## Что появится на диске

| Путь | Содержимое |
|---|---|
| `data/portfolio_*` | кэш train/sim/val pickle |
| `checkpoints/sb3/` | PPO zip + `vecnormalize.pkl` |
| `checkpoints/sb3_best/` | лучшая модель по eval |
| `logs/traider/` | TensorBoard |

## Переменные окружения

| Переменная | По умолчанию |
|---|---|
| `DATA_DIR` | `data` |
| `CHECKPOINT_DIR` | `checkpoints` |
| `LOG_DIR` | `logs/traider` |
