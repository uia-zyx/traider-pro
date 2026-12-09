# JSON job обучения

Входной контракт для библиотеки, CLI и будущего REST: **акции + время обучения**.

## Загрузка

```python
from traider import load_training_job, TrainingJob, parse_training_time

job = load_training_job("configs/train_default.json")
print(job.config.tickers)   # ['SBER', ...]
print(job.timesteps)        # int

# из dict (REST body)
job = TrainingJob.from_dict({
    "tickers": ["SBER", "GAZP"],
    "training_time": "30m",
})
```

## Минимальный JSON

```json
{
  "tickers": ["SBER", "YDEX", "LKOH", "MTLR"],
  "training_time": "2h"
}
```

## Поля

### Обязательные по смыслу

| Поле | Тип | Описание |
|---|---|---|
| `tickers` / `stocks` | `string[]` или объекты | Список акций. Если нет — default 4. |
| `training_time` **или** `timesteps` | string / number | Бюджет обучения |

### `training_time`

| Значение | Смысл |
|---|---|
| `120000` / `"120000"` | ровно N timesteps |
| `"90s"` | секунды × `steps_per_second` |
| `"30m"` | минуты |
| `"2h"` / `"1.5h"` | часы |
| `"1d"` | сутки |

`steps_per_second` (default **1800**) — оценка FPS среды для перевода wall-time → steps.

Примеры:

```text
"30m"  + 1800 sps → 3_240_000 steps
"2h"   + 1800 sps → 12_960_000 steps
```

### Акции

**Вариант A — список тикеров:**

```json
{ "tickers": ["SBER", "YDEX", "LKOH", "MTLR"] }
```

**Вариант B — со стилями:**

```json
{
  "tickers": ["SBER", "YDEX"],
  "styles": {
    "SBER": "conservative",
    "YDEX": "growth"
  }
}
```

**Вариант C — объекты:**

```json
{
  "tickers": [
    { "ticker": "SBER", "style": "conservative", "vol_spike_mult": 1.5 },
    { "ticker": "MTLR", "style": "speculative", "vol_spike_mult": 2.3 }
  ]
}
```

Стили: `conservative` | `growth` | `cyclical` | `speculative` | `default`.

### Опциональные (прокидываются в `TrainConfig`)

| Поле | Default | Описание |
|---|---|---|
| `initial_capital` | `1000000` | Стартовый кэш |
| `fee_rate` | `0.0003` | Комиссия на сторону (0.03%) |
| `slippage` | `0.0001` | Adverse slippage |
| `lot_size` | `1` | Лотность |
| `episode_len` | `2500` | Баров 10m на эпизод (~46 дней) |
| `num_envs` | `16` | Параллельные env |
| `net_arch` | `[512,512,256]` | MLP |
| `lr`, `gamma`, … | см. `TrainConfig` | PPO-гиперпараметры |
| `steps_per_second` | `1800` | Только для перевода `training_time` |

## Примеры в репо

- `configs/train_default.json` — 4 акции, `2h`
- `configs/train_short.json` — 4 акции, `120000` steps

## Сохранение job

```python
job.save_json("configs/my_run.json")
```
