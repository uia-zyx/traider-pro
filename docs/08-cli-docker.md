# CLI и Docker

Команда `traider` устанавливается из `pyproject.toml`. Её эквивалент — `python -m traider.cli`. Список аргументов можно проверить через `traider <команда> --help`.

## Alpha и оценка

```bash
traider screen-universe
traider build-features -c configs/alpha.json
traider train-alpha-rank -c configs/alpha.json
traider nested-wf-rank -c configs/alpha.json
traider backtest-alpha -c configs/alpha.json \
  --model checkpoints/alpha/alpha_rank_v3_vol.joblib
```

`train-alpha` обучает классификатор, `train-alpha --optuna` подбирает его параметры. `train-alpha-rank` строит регрессионный скор для ранжирования. `nested-wf-rank` по умолчанию сохраняет отчёт в `logs/nested_wf_rank/latest.json`. Типовой backtest создаёт отдельную папку под `logs/sims/`.

## RL

```bash
traider train-rl -c configs/rl_sber.json --agent qrdqn_bal
traider train-rl-sweep -c configs/rl_top10.json
traider backtest-rl --model checkpoints/rl/policy.zip
```

Подставьте фактический путь к политике и сохраните рядом её метаданные. Дополнительный `-c` у команды backtest позволяет явно заменить параметры теста. Отчёт перебора и ZIP моделей сохраняются под `checkpoints/rl/`.

## NoteTorch

```bash
python -m traider.models.note.cli --config experiments/study_note_torch_5/config.json
```

Команда сохраняет чекпойнт, отчёт и кривую капитала в каталоге прогона. Для запуска с встроенным в SDK пресетом уберите аргумент `--config`.

## Docker Compose

Штатный образ включает CPU PyTorch и подходит для запуска без NVIDIA.

```bash
docker build -t traider:latest .
docker compose -f docker-compose.train.yml --profile alpha run --rm train-alpha-rank
docker compose -f docker-compose.train.yml --profile eval run --rm nested-wf-rank
docker compose -f docker-compose.train.yml --profile rl run --rm train-rl-smoke
```

Пробный RL-сервис запускает один короткий цикл на SBER и сохраняет отдельные артефакты в `checkpoints/rl_smoke/`. Для полного перебора используйте сервис `train-rl-sweep`.

[Запуск API и UI](02-quickstart.md) использует тот же образ. `API_RELOAD=1` включает автоматический перезапуск API при изменениях исходников. Запускайте длительное обучение с обычным режимом `API_RELOAD=0`.
