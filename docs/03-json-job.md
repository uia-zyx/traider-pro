# Конфигурации и задания

| Конфигурация | Назначение |
| --- | --- |
| `configs/alpha.json` | Признаки, скрининг, LightGBM и хронологическая оценка |
| `configs/portfolio.json` | Веса, плечо, комиссия, проскальзывание и перенос |
| `configs/rl_sber.json`, `configs/rl_top10.json`, `configs/rl_top30.json` | Акции, интервалы, горизонты, бюджет RL и модель исполнения |
| `traider/models/note/default_config.json` | Пресет NoteTorch, доступный в установленном пакете |

Пример конфигурации Alpha для трёх бумаг. При пустом списке используется вселенная из скрининга.

```json
{
  "tickers": ["SBER", "LKOH", "GAZP"],
  "lookback_days": 1400,
  "holdout_months": 6,
  "horizon": 54,
  "n_splits": 4
}
```

Сохраните файл как `configs/alpha_local.json`, затем выполните `traider train-alpha-rank -c configs/alpha_local.json`. Для walk-forward задайте `train_months`, `val_months`, `test_months` и при необходимости `max_folds`. Размер шага должен оставлять тестовые окна непересекающимися.

В HTTP API конфигурация передаётся в поле `config` запроса `POST /api/jobs`.

```json
{
  "type": "train_rl_sweep",
  "config": {
    "tickers": ["SBER"],
    "lookback_days": 900,
    "interval_minutes": 60,
    "holdout_months": 12,
    "n_models": 1,
    "timesteps_scale": 0.01
  }
}
```

Тяжёлые задачи выполняются по одной. Продолжительность зависит от числа бумаг, моделей, баров и бюджета шагов. Список типов задач находится в [OpenAPI](http://localhost:29173/api/docs). Запрос и результат доступны по идентификатору задачи.
