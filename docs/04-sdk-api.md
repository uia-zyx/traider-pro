# Python API

Четыре встроенных алгоритма доступны через общий SDK. Список возвращает метод `catalog()`.

```python
from traider.sdk import TrainingContext
from traider.sdk.application import application_pipeline

pipeline = application_pipeline(plugins=False)
context = TrainingContext(
    config={"tickers": ["SBER", "LKOH", "GAZP"], "lookback_days": 1400},
    data_dir="data",
    checkpoint_dir="checkpoints",
    artifact_dir="logs/sdk_run",
)
result = pipeline.run("train_alpha_rank", context)
print(result.to_dict())
```

Контракт `TrainingAlgorithm` задаёт `id`, `title` и `run(context)`. Можно передать свои реализации напрямую в `TrainingPipeline([algorithm])`. Для установки расширения отдельным пакетом используйте группу entry point `traider.training` и фабрику без аргументов. К загрузке допускаются имена, включённые оператором в `TRAIDER_TRAINING_PLUGINS`.

Публичный пакет экспортирует `Broker`, `SimBroker`, `PortfolioEngine` и `backtest_alpha_portfolio` для управления весами и симуляции исполнения.

Оценка неизменённого чекпойнта RL использует параметры из хранимых рядом метаданных.

```python
from traider.rl.backtest import backtest_policy

result = backtest_policy(
    policy_path="checkpoints/rl/<policy>.zip",
    data_dir="data",
    split="test",
)
print(result["ret"], result["sharpe"])
```

Для этой команды требуется установить `traider[rl]`. Бэктест записывает метрики в `summary.json` и путь капитала в `equity.parquet`. Храните ZIP вместе с метаданными `.zip.meta.json` и состоянием нормализации, если модель его использует.
