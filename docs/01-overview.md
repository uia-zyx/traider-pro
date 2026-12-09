# Обзор и архитектура

## Назначение

`traider` учит long-only портфель по N акциям MOEX:

1. грузит/кэширует OHLCV + фичи;
2. крутит Gymnasium `PortfolioEnv` с live-like `SimBroker`;
3. обучает SB3 PPO;
4. оценивает на sim/val окнах;
5. отдаёт `Trainer.status` для будущего REST.

## Дерево пакета

```text
traider/
  __init__.py      # публичный API
  job.py           # TrainingJob из JSON
  config.py        # TrainConfig
  universe.py      # Universe / StockSpec / Style
  cli.py           # traider train|eval|status
  broker/
    base.py        # абстрактный Broker
    sim.py         # SimBroker (live-like fills)
  data/
    moex.py        # ISS + parquet backup
    features.py    # индикаторы + style-сигналы
    dataset.py     # train/sim/val кэш
  env/
    portfolio.py   # PortfolioEnv
  train/
    trainer.py     # Trainer.fit / evaluate / status
    callbacks.py   # логи hit10/hit40
configs/             # примеры JSON job
```

## Поток

```text
JSON job / CLI
    → TrainingJob (tickers, timesteps, TrainConfig)
        → build_dataset (MOEX/backup → pickle)
            → PortfolioEnv + SimBroker
                → PPO.learn
                    → checkpoints + VecNormalize
                        → evaluate(sim|val)
```

## Принципы

- **Один портфель** на все тикеры (веса ∈ [0,1], сумма ≤ 1, остаток = кэш).
- **Без look-ahead**: решение на close `t`, fill на open `t+1`.
- **Комиссии как live**: 0.03% вход + 0.03% выход.
- **Broker-контракт**: sim и будущий live — один интерфейс.
- **Масштаб N акций**: `Universe.from_tickers([...])` (4 сейчас, 30+ позже).
