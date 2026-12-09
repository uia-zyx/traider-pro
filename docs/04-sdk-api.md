# Python SDK API

## Публичный импорт

```python
from traider import (
    Broker,
    SimBroker,
    PortfolioEnv,
    StockSpec,
    Style,           # через traider.universe
    TrainConfig,
    TrainingJob,
    Trainer,
    TrainResult,
    Universe,
    load_training_job,
    parse_training_time,
)
```

## `Universe` / `StockSpec`

```python
from traider import Universe
from traider.universe import Style, StockSpec

u = Universe.default()  # SBER, YDEX, LKOH, MTLR
u = Universe.from_tickers(["SBER", "GAZP", "LKOH"])
u = Universe.from_tickers(
    ["SBER", "YDEX"],
    style={"SBER": Style.CONSERVATIVE, "YDEX": Style.GROWTH},
)
u = u.extend(["ROSN", "NVTK"])  # для 30+ акций
print(u.tickers, u.size)
```

## `TrainConfig`

Датакласс гиперпараметров + `universe`.

```python
from traider import TrainConfig, Universe

cfg = TrainConfig(
    universe=Universe.from_tickers(["SBER", "YDEX", "LKOH", "MTLR"]),
    total_timesteps=500_000,
    fee_rate=0.0003,
    episode_len=2500,
)
cfg = TrainConfig.from_json("configs/train_short.json")
```

Важные поля: `fee_rate`, `slippage`, `lot_size`, `episode_len`, `num_envs`, `total_timesteps`, `net_arch`, `initial_capital`.

Свойства:

- `cfg.tickers`
- `cfg.trading_fee` — одна сторона
- `cfg.round_trip_fee` — вход+выход (`2 * fee_rate`)

## `TrainingJob`

См. [03-json-job.md](03-json-job.md).

```python
job = load_training_job("configs/train_default.json")
trainer = Trainer(job.config)
trainer.fit(timesteps=job.timesteps)
```

## `Trainer`

Программный API (REST потом обернёт те же методы).

```python
trainer = Trainer(
    cfg,
    data_dir="data",
    checkpoint_dir="checkpoints",
    log_dir="logs/traider",
)

info = trainer.prepare(force=False)   # датасет
result = trainer.fit(timesteps=120_000)
metrics = trainer.evaluate(split="sim", n_episodes=16)
print(trainer.status)
```

### `status` (для polling)

```json
{
  "state": "idle|preparing|running|completed|error",
  "error": null,
  "tickers": ["SBER", "YDEX", "LKOH", "MTLR"],
  "n_assets": 4,
  "timesteps_target": 120000,
  "metrics": {},
  "model_loaded": false
}
```

### `TrainResult`

- `model_params: int`
- `final_path: str`
- `eval: dict` — результат `evaluate` после fit

### `evaluate`

- использует тот же `episode_len` и sampling окон, что train (не «весь хвост с бара 0»);
- грузит `sb3_best/best_model.zip` или последний checkpoint;
- применяет `vecnormalize.pkl`, если совместим;
- возвращает `ret`, `hit10`, `hit40`, `ep_rets`, `equity`.

## `PortfolioEnv` / `make_portfolio_env`

Низкоуровневая Gym-среда. Обычно создаётся внутри `Trainer`.

```python
from traider.env import make_portfolio_env

env = make_portfolio_env(frames, cfg)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(action)
```

Action: `Box(0..1)` shape `(N,)` — целевые long-веса.  
Obs: фичи всех тикеров + веса + momentum + equity/cash/step.
