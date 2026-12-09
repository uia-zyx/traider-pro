# SDK обучения Traider

Штатные сценарии Лаборатории запускаются через `traider.sdk`. Реестр даёт backend список алгоритмов. API создаёт отдельную задачу, runner запускает выбранный алгоритм в отдельном процессе, а UI получает состояние задачи и отчёт по её ID.

| Каталог | Назначение |
| --- | --- |
| `traider/sdk/` | Контракт обучения, реестр, CLI и адаптеры штатных алгоритмов |
| `traider/models/cross_sectional/` | Признаки, PyTorch-модель и портфельный тест для 15–30 акций |
| `traider/models/note/` | Устанавливаемая архитектура, признаки, обучение и профиль NoteTorch |
| `traider/alpha/`, `traider/rl/` | Реализации обучения и проверки Alpha и RL |
| `apps/web/src/` | Интерфейс, общий клиент API и состояние задач |
| `configs/` | Профили обучения, портфеля и стартовые списки |
| `DATA_DIR/state/` | Сохранённые списки, параметры счёта и результаты отбора |
| `DATA_DIR/` | Свечи и кэш признаков |
| `CHECKPOINT_DIR/` | Чекпоинты |
| `API_JOBS_DIR/<job-id>/` | Входная конфигурация, журнал, артефакты и результат отдельной задачи |

## Запуск Python API

```python
from pathlib import Path
from traider.sdk import TrainingContext
from traider.sdk.application import application_pipeline

pipeline = application_pipeline()
context = TrainingContext(
    config={"tickers": ["SBER", "LKOH", "GAZP"], "holdout_months": 12},
    data_dir=Path("data"),
    checkpoint_dir=Path("checkpoints"),
    artifact_dir=Path("logs/research/run-01"),
)
result = pipeline.run("train_alpha_rank", context)
print(result.to_dict())
```

Команда `traider-train list` показывает реестр. Для запуска используется `traider-train run <algorithm_id> --config config.json --data-dir data --checkpoint-dir checkpoints --artifact-dir logs/research/run-01`. Эквивалентная команда начинается с `python -m traider.sdk`. Для CLI и веб-задач `sdk-result.json` сохраняет `algorithm_id`, `ok` и `payload`. Существующие CLI-команды Rank Alpha, nested walk-forward и RL sweep используют те же адаптеры. В Лаборатории команда «Обучить LightGBM» запускает обучение и walk-forward последовательно внутри одной серверной задачи. Задача продолжает работу при закрытии вкладки.

Основной сценарий `train_cross_sectional` доступен как штатный алгоритм в `train_sdk`. Для CLI-среды установите `traider[cross-sectional]`; в контейнере API PyTorch уже установлен. Готовая конфигурация указывает 22 акции и конец данных. [Воспроизводимый годовой прогон](reports/2026-12-09-cross-sectional-moex.md)

## Подключение алгоритма

Реализуйте объект с `id`, `title` и методом `run(context)`. Метод получает конфигурацию и пути как `Path`, сохраняет модель и отчёты в переданных каталогах и возвращает словарь с метриками. Например, следующий интерфейс проверяет наличие локальных входных данных и записывает диагностический отчёт.

```python
from traider.sdk import TrainingContext

class ArchiveCheck:
    id = "archive_check"
    title = "Проверка локального архива"

    def run(self, context: TrainingContext):
        files = sorted(context.data_dir.glob("moex_universe_backup/parquet/*_10m.parquet"))
        return {"ok": bool(files), "files": [p.name for p in files]}

def create_algorithm():
    return ArchiveCheck()
```

Добавьте фабрику в `pyproject.toml` своего пакета. Имя точки входа должно совпадать с `id`. Версии библиотек обучения указываются в зависимостях пакета алгоритма.

```toml
[project.entry-points."traider.training"]
archive_check = "my_trader_extension:create_algorithm"
```

Установите пакет в Python-среду, где работает backend. Укажите разрешённые имена через `TRAIDER_TRAINING_PLUGINS=archive_check` и перезапустите backend. Для контейнера установите расширение в образ API и передайте переменную Compose. После подключения алгоритм появится в разделе «Алгоритмы обучения». Там задаются параметры и открываются журнал и результат. В Python-коде можно также передать свой объект напрямую в `TrainingPipeline([ArchiveCheck()])`.

Параметры веб-задачи передаются через `POST /api/jobs`.

```json
{"type": "train_sdk", "config": {"algorithm_id": "archive_check", "parameters": {}}}
```

Каталог доступен через `GET /api/training/algorithms`. Для задачи используются `GET /api/jobs/{id}`, `GET /api/jobs/{id}/events` и `GET /api/jobs/{id}/result`. В HTTP-ответе поля отчёта сохранены в привычном для Лаборатории плоском формате с полем `training_algorithm`.

Стратегия отвечает за подготовку признаков, обучение и расчёт метрик. Для торговой оценки фиксируйте хронологию обучения, валидации и теста, цену исполнения и издержки. Параметры выбираются до итоговой проверки. SDK запускает и сохраняет исследовательские задачи. Связь со счётом и ручные либо фоновые действия задаются отдельным контуром терминала.
