# Первоначальный план разработки

Исторический документ. Актуальная архитектура и команды описаны в [индексе документации](README.md).

## Сделано

- [x] SDK-пакет `traider` (`pip install -e .`)
- [x] JSON job: `tickers` + `training_time`
- [x] `Trainer` + `status` под REST
- [x] `SimBroker` live-like (fill t+1, fee 0.03%+0.03%)
- [x] Universe на N акций
- [x] CLI / Docker train+sim
- [x] Документация `docs/`

## Дальше

### REST API + Vue UI

- [x] `traider.api` (FastAPI) на образе `traider:latest` без rebuild
- [x] Jobs через subprocess CLI + SSE
- [x] Data / models / live-stub endpoints
- [x] Vue UI: train, sim, models, data, live template

### LiveBroker

Реализация `Broker` для выбранной площадки (Тинькофф / Finam / …):

- те же `rebalance_to_weights` / позиции / кэш;
- paper mode → live mode.

### 30+ акций

- JSON со списком 30 тикеров уже принимается;
- оптимизация obs/policy (shared torso, ticker embeddings);
- батч-загрузка MOEX / backup universe.

### Качество симуляции

- очередь ордеров, reject, trading hours;
- отдельный calendar-month report (кроме window metrics);
- walk-forward eval.
