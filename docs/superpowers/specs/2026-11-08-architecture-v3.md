# Traider v3 — архитектура для устойчивой торговли (цель 100–500% годовых)

Дата: 2026-11-08. Ветка: `feat/universal-trading-v2`.
Статус: спецификация к исполнению. Заменяет PPO-prior подход целиком.

---

## 0. Факты, на которых построен план

Все измерения сделаны на этой ветке, в Docker `traider:latest`, с честным `walk-forward` (холдаут не участвовал ни в обучении, ни в подборе).

| Что | Результат |
|---|---|
| `best_15x_3m70` walk-forward 2025-01 → 2026-11 (23 мес) | continuous **−99 %**, 21/23 месяца в минусе, maxDD −99 % |
| Тот же чекпоинт, holdout 6 мес (2026-06 → 11) | compound **−66 %**, 5/6 месяцев в минусе |
| Сделок в месяц | ~800 (≈40/день на 15 бумаг) — комиссии + шум |
| PPO `universal_v2` дообучение (resume) | ep_ret −9 % через 180k шагов |
| **Alpha LightGBM v1** (20 фич, 17 бумаг, triple-barrier +5 %/−2.5 %, H=54 бара) | **holdout AUC 0.83, AP 0.15 при базе 3.1 %** — lift ×5 |

Вывод: решающее ядро (PPO + ручной prior) не содержит edge и не чинится тюнингом. Supervised-alpha на простых причинных фичах уже показывает воспроизводимый сигнал на замороженном холдауте. Строим систему вокруг него.

---

## 1. Что такое 100–500 % годовых в терминах системы

Логарифмический рост при дробном Келли \(c\): \(g \approx \tfrac{c(2-c)}{2} S^2\), где \(S\) — годовой Sharpe.

| Цель | \(\ln\) | Sharpe при half-Kelly | Вероятность просадки ≥50 % |
|---|---|---|---|
| ×2 (+100 %) | 0.69 | ≈1.4 | ~12 % |
| ×3 (+200 %) | 1.10 | ≈1.7 | ~12 % |
| ×6 (+500 %) | 1.79 | ≈2.2 | ~12 % |

Следствия для архитектуры (не пожелания, а требования):

1. **Sharpe ≥ 1.5–2.0 без плеча** на холдауте и walk-forward — иначе плечо только ускоряет разорение.
2. **Плечо 2–4× и шорты** — лонг-only спот на 15 бумагах физически не даёт 100 %+. Нужны фьючерсы MOEX / маржинальные шорты.
3. **Много независимых ставок**: 50–100 бумаг × несколько горизонтов × long/short → 200+ сделок в год с положительным матожиданием после комиссий.
4. **Контроль просадки встроен в размер позиции**, а не в reward.

Честная оговорка: 500 % годами — верхняя граница, достижимая на небольшом капитале при Sharpe > 2. Система должна **измерить** свой Sharpe и из него вывести плечо, а не наоборот.

---

## 2. Что удаляем (костыли, без замены внутри них)

| Удалить | Почему |
|---|---|
| `PortfolioEnv._signal_prior`, `_compute_signal_bias`, `_has_day_impulse`, lock/switch/unlock, `_day_mode`, `_pick_start` curriculum | ~400 строк ручных порогов, подогнанных под MVID/SMLT. Доказано −99 %. |
| Все бонусы в reward: `_close_trading_day`, `_equity_rung_bonus`, terminal-бонусы за target, «держи лидера» | Reward hacking: ep_rew↑ при ep_ret≈0 (есть в комментариях кода). |
| `signal_prior_mix`, `prior_*`, `lock_th`, `lead_th`, `switch_th`, `unlock_th`, `min_lock_bars`, `entry_boost`, `exit_dampen`, `prior_temp`, `style_signal_mix`, `rvol_gate`, `squeeze_bonus`, `impulse_*`, `signal_bias_*`, `compound_daily`, `target_ret_10/40`, `min_bh_window` | Параметры костыля. Исчезают вместе с ним. |
| `traider/day_gate.py`, `market_calibrate.py`, `sim_align.py`, `adapt_templates.py` | Вторая сеть и калибровка порогов поверх сломанного ядра. Заменяются `regime/`. |
| `train/sim_optuna.py` | Optuna по prior на том же периоде, где меряем — чистый overfit. |
| `universe.Style`, `features._style_signals`, `feature_entry_signal`, `feature_exhaustion` | Ручные «стили» бумаг и if-else правила входа. Модель сама учит взаимодействия. |
| 22 из 25 JSON в `configs/`, `scripts/_archive/*`, `scripts/*pipeline*`, `train_day_gate.py`, `overnight_max.py`, `max_extract_pipeline.py` | Одноразовые эксперименты. Остаются 3 шаблона: `data.json`, `alpha.json`, `portfolio.json`. |
| SB3 PPO как решающий слой | Sample complexity + нестационарность + 15 бумаг = не обучается. RL допустим только позже как execution-timing поверх готовых сигналов, и только если побьёт baseline на холдауте. |
| `print(...)` как логирование (38 мест) | Нечитаемо, не парсится, нет контекста run_id. |

Что **сохраняем**: `data/moex.py` + parquet backup, `data/align.py`, `SimBroker` (расширяем), `broker/bcs/*`, `broker/virtual.py`, `eval/walk_forward.py`, `eval/metrics.py`, `alpha/*`, `risk/*`, FastAPI + Vue UI (переподключаем к новым отчётам).

---

## 3. Целевая архитектура

```
traider/
├── data/          загрузка MOEX/бэкап, календарь торгов, align, feature_store (parquet, версии)
├── features/      чистые причинные трансформации; registry; cross-sectional ranks; HTF resample
├── labels/        triple-barrier (мульти-горизонт), meta-labels, sample uniqueness weights
├── alpha/         модели (LightGBM → TFT), purged CV + embargo, калибровка, отчёты по децилям
├── regime/        HMM/классификатор по индексу+breadth → exposure ∈ [0, max_leverage]
├── portfolio/     сигнал → веса: edge-фильтр, vol-target, дробный Келли, лимиты, turnover budget
├── risk/          PositionManager (ATR stop / BE / scale-out / trail / time-stop), kill-switch
├── execution/     Broker protocol; SimBroker (реалистичный); VirtualBroker; BCS live — один код
├── backtest/      event-driven engine (тот же путь, что live), walk-forward, bootstrap/DSR/PBO
├── monitoring/    structured logging, trades/equity parquet, PSI/калибровка drift, алерты
└── ops/           retrain scheduler, model registry (MLflow), champion/challenger, rollback
```

### 3.1 Поток решения на каждом баре

```
bar close t
  → features[t]            (только прошлое; тест: добавление будущих баров не меняет строку t)
  → alpha: P(hit +X до −Y | H), E[ret/vol], по каждому (ticker, horizon), long и short
  → regime: exposure_frac ∈ [0, L_max]  (по индексу, breadth, vol)
  → portfolio: edge_i = P·pt − (1−P)·sl − fees;  keep edge_i > τ;
               w_i ∝ edge_i / σ_i;  vol-target;  per-name ≤ 15 %, sector ≤ 35 %, gross ≤ exposure_frac
  → risk: PositionManager обновляет стопы/трейл/time-stop по открытым; kill-switch по DD
  → execution: заявки на open t+1, participation ≤ 5 % объёма бара, спред per-name, gap-aware
  → monitoring: строка в trades/equity parquet, structured log
```

Один и тот же код для backtest / paper / live. Разница только в реализации `Broker`.

### 3.2 Data & features

- Вселенная: ликвидные 60–100 бумаг MOEX (медианный оборот), включая делистинг (survivorship bias). Индексы IMOEX/RTSI, USD/RUB, Brent, ключевая ставка.
- Таймфреймы: 10m (исполнение), 1h и 1d (контекст) — resample причинно (бар закрыт).
- Feature store: parquet партиции `ticker/year`, колонка `feature_version`, манифест с хэшем кода трансформации.
- Фичи — **только относительные и нормированные** (z-score по rolling-окну бумаги): доходности мульти-горизонт, ATR %, RVol, гэп, позиция в дневном диапазоне, время суток, дни до экспирации/отчёта, HTF-тренды, **cross-sectional rank** момента/объёма среди вселенной на том же баре, относительная к индексу доходность, секторная относительная.
- Без `ticker_id` во входе модели → модель переносится на новые бумаги.
- Тесты: no-lookahead (есть `test_feature_leakage_smoke.py`, расширить на все фичи), стабильность версии.

### 3.3 Labels

- Triple-barrier по сетке: (pt, sl, H) ∈ {(2 %, 1 %, 1д), (5 %, 2.5 %, 3д), (10 %, 5 %, 10д)}, барьеры в единицах ATR, а не фиксированных %, чтобы быть сравнимыми между бумагами.
- Зеркальные метки для шорта.
- Регрессионная цель: `ret_at_exit / σ` (risk-adjusted), для ранжирования.
- Sample weights по уникальности (перекрывающиеся метки) — иначе CV завышен.
- Meta-label: вторая модель «брать ли сигнал первичной и каким размером».

### 3.4 Alpha

- База: pooled LightGBM на всех бумагах (уже даёт AUC 0.83 на 20 фичах). Расширяем фичи, добавляем шорт и мульти-горизонт.
- Валидация: **purged k-fold + embargo = H**, walk-forward рефит ежемесячно, холдаут 6 мес неприкосновенен до финального отчёта.
- Калибровка вероятностей (isotonic) на val — иначе edge-формула врёт.
- Метрики модели: AUC, AP, Brier, ECE, **net return и precision по децилям скоринга после комиссий**, стабильность SHAP-важностей между фолдами.
- TFT/трансформер по истории + cross-attention между бумагами — отдельный эксперимент, в прод только если бьёт LGBM на холдауте по net-return децилей.

### 3.5 Regime

- Вход: IMOEX 1h/1d (realized vol, тренд), breadth (% бумаг выше EMA50), среднее RVol, корреляция вселенной.
- Модель: HMM 3 состояния или LGBM «Sharpe индекса на 5д > 0».
- Выход: `exposure_frac` ∈ {0, 0.5, 1.0, …, L_max}. Заменяет `signal_bias`, `day_gate`, `market_calibrate`.

### 3.6 Portfolio & risk

- Edge-фильтр с явными комиссиями; vol-target портфеля 25–40 % годовых; дробный Келли \(c = 0.3–0.5\) от измеренного edge.
- Лимиты: имя ≤ 15 %, сектор ≤ 35 %, gross ≤ exposure·L_max, оборот/день ≤ бюджет.
- `PositionManager` (уже есть): ATR-стоп 2×, BE при +1R, scale-out 40 % при +1.5R, трейл 2.5×ATR, time-stop = H.
- Kill-switch: дневной убыток −3 % → стоп на день; DD −20 % → exposure/2; DD −30 % → полная остановка + алерт.
- Шорты: фьючерсы на акции/индекс или маржинальный шорт; учитываем borrow fee и доступность.

### 3.7 Execution & sim

- Решение на close t → fill на open t+1 (уже).
- Participation cap 5 % объёма бара (сделано 10 %, ужесточить), спред per-name из истории (hl-range proxy), gap-aware fill, торговый календарь MOEX (аукционы, праздники), reject при нулевом объёме.
- Комиссии 0.03 % + 0.03 % + borrow для шортов; проскальзывание логируется и сравнивается live vs sim ежедневно.

### 3.8 RL — только как опциональный execution-слой

Если когда-либо: obs = выходы alpha/regime + состояние позиции, action = тайминг/размер внутри лимитов risk. Reward = \(\Delta\log(\text{equity})\) с CVaR-штрафом, без бонусов. Равномерные старты окон. Включать только при победе над детерминированным portfolio-слоем на холдауте.

---

## 4. Логирование и статистика (обязательная часть системы)

### 4.1 Логи

- Stdlib `logging` + JSON-форматтер (или `structlog`), один логгер на модуль, контекст: `run_id`, `stage`, `ticker`, `ts`, `git_sha`, `config_hash`, `feature_version`.
- Уровни: DEBUG (per-bar в sim выключен по умолчанию), INFO (сделки, ребалансы, смена режима), WARNING (reject, partial fill, drift), ERROR (брокер, данные).
- Все `print` удалить.

### 4.2 Данные о торговле (parquet, append-only)

`trades.parquet` — одна строка на сделку:
`run_id, ticker, side, entry_ts, exit_ts, entry_px, exit_px, qty, fees, slippage_bps, alpha_p, alpha_edge, regime_frac, horizon, exit_reason{stop,trail,time,signal,kill}, R_multiple, bars_held, pnl`.

`equity.parquet` — одна строка на бар:
`run_id, ts, equity, cash, gross_exp, net_exp, n_pos, regime_frac, turnover, fees_cum, dd`.

`signals.parquet` — скоринг каждого (ticker, ts, horizon): `p_long, p_short, edge, rank, taken`.

Манифест прогона: git sha, хэш конфига, версия данных/фич, сиды, временные границы train/val/holdout.

### 4.3 Метрики производительности

CAGR, Sharpe, Sortino, Calmar, maxDD + длительность, win rate, profit factor, expectancy (₽ и R), payoff ratio, оборот, fee drag %, сделок/месяц, время в рынке %, таблица по месяцам, вклад по бумагам, по режимам, по часу дня, по горизонту.

### 4.4 Статистическая валидность (защита от самообмана)

- **Deflated Sharpe Ratio** с учётом числа испытаний (все конфиги/фолды считаются).
- **PBO** (Probability of Backtest Overfitting) через CSCV.
- Блочный bootstrap доверительных интервалов Sharpe.
- Monte Carlo на перемешанных сделках → распределение просадок → выбор плеча под допустимую DD.
- Минимальная длина бэктеста для заявленного Sharpe.
- Alpha drift: PSI по фичам и по скорам еженедельно, ECE калибровки; при выходе за порог — challenger-рефит.
- Live vs sim: ежедневное сравнение проскальзывания и PnL, порог расхождения 30 %.

### 4.5 Тесты

- No-lookahead для каждой фичи (параметризованный тест).
- Sim-parity: одна и та же последовательность решений в SimBroker и VirtualBroker даёт одинаковые сделки.
- Детерминизм: одинаковый сид → одинаковый equity-путь.
- Holdout-изоляция: тест, что ни один train/val split не пересекает `holdout_cut`.

---

## 5. План работ по фазам (с критериями приёмки)

### Фаза A — вырезать костыли, зафиксировать baseline (1 нед)
- Удалить всё из раздела 2; `PortfolioEnv` остаётся только как тонкая обёртка для опционального RL (или удаляется).
- Внедрить structured logging и `trades/equity/signals.parquet` в backtest-engine.
- Приёмка: репозиторий собирается, тесты зелёные, отчёт walk-forward строится из parquet, а не из trace-JSON.

### Фаза B — данные и фичи (1–2 нед)
- Вселенная 60–100 + индексы/FX/нефть; delisted.
- Feature registry v4: относительные, HTF, cross-sectional, без стилей.
- Feature store parquet + no-lookahead тесты на все фичи.
- Приёмка: `traider build-features` детерминирован, манифест с хэшами, тесты зелёные.

### Фаза C — alpha v2 (2 нед)
- Метки ATR-барьеры × 3 горизонта × long/short; uniqueness weights; meta-labels.
- Purged CV + embargo; калибровка; отчёт по децилям net-of-fees.
- Приёмка: holdout AUC ≥ 0.80 на всех горизонтах; **верхний дециль даёт положительный net return после комиссий** на холдауте; PSI train→holdout < 0.2.

### Фаза D — regime + portfolio + risk + sim (2 нед)
- Regime-модель; portfolio-слой; подключить `PositionManager`; ужесточить `SimBroker`.
- Backtest-engine event-driven (общий путь с live).
- Приёмка на холдауте без плеча: **Sharpe ≥ 1.5, maxDD < 20 %, не более 2 убыточных месяцев подряд, fee drag < 25 % валовой прибыли**, DSR > 0 при учтённом числе испытаний.

### Фаза E — плечо и шорты (1 нед)
- Фьючерсы/шорты в брокере и sim; Monte Carlo по сделкам → плечо под DD-толерантность.
- Приёмка: выбранный коридор доходности (100–500 %) с P(DD ≥ 50 %) ≤ заданной; живёт на холдауте.

### Фаза F — ops и paper (2–3 мес календарно, 1 нед кода)
- MLflow registry, еженедельный рефит, champion/challenger по holdout-Sharpe и DD, авто-откат.
- Paper на VirtualBroker через BCS-данные; дашборд live vs sim.
- Приёмка: 2–3 мес paper, расхождение с бэктестом ≤ 30 %, drift-алерты работают.

### Фаза G — live
- 10–20 % капитала, наращивание при подтверждении метрик, kill-switch включён.

---

## 6. Аудит системы обучения, архитектуры модели и профилей

### 6.1 Измерения (прогон `traider-3m70`, 7M шагов; железо: i5-11400F 12 потоков, RTX 4060 8 GB, 32 GB RAM)

| Параметр | Факт | Следствие |
|---|---|---|
| Throughput PPO | **523 fps**, 8 env `DummyVecEnv`, CUDA | GPU util 3 %, 1 ядро CPU из 12 |
| `steps_per_second` в конфиге | 1800 (захардкожено) | «90m» → реально ~5 ч; `universal_v2` 12.96M шагов ≈ 7 ч |
| Сеть | auto → XL `(1024,512,512,256)`, 2.83M params | Выбор по числу тикеров, не по данным (~70k баров × 15) → переобучение |
| Obs | плоский вектор 483 = 15×30 + 33 | Не инвариантен к числу/порядку бумаг; новая корзина = новая модель |
| Action | Gaussian + clip [0,1], `log_std_init=−1.5` | Смещённые градиенты на границах; веса не на симплексе |
| Reward | log-ret ×500 + ~10 shaping-бонусов | Политика максимизирует бонусы (train hit10 26 % при ep_ret −2.7 %) |
| Старты эпизодов | `_pick_start`: 40 % из топ-8 % окон по BH | Train-распределение ≠ рынок → −99 % на walk-forward |
| Селекция best | `EvalCallback` 3 эпизода val | Шум; выбирается удачный сид, а не модель |
| Нормализация | `VecNormalize(norm_obs, clip 10)`, reward без нормы | ОК, но obs_rms при resume меняется — дрейф между train и eval |
| Optuna PPO | 80k шагов/трайл, score = ret + 0.2·hit10 на 6 эпизодах | Оптимизация шума |
| Env step | Python-циклы по тикерам в `_signal_prior`, `_short_mom`, `float()` касты | Основной bottleneck fps |
| Features | pandas rolling per ticker, Parabolic SAR — Python-цикл O(n) | Пересчёт при смене cache_tag; минуты на 17 бумаг |
| Alpha v1 (MVP) | один time-split, без весов классов (pos 2–3 %), triple-barrier O(n·H) на Python | AUC 0.83 получен «вопреки»; CV завышен перекрытием меток |
| Docker | `uv pip install` lightgbm/sklearn при каждом запуске `train-alpha` | +40 с на старт, невоспроизводимо |

### 6.2 Что меняем в тренировочном контуре

**Главное решение**: обучающий контур строится вокруг supervised-alpha (LightGBM → при доказанной выгоде нейросеть). PPO-контур удаляется из критического пути; если RL вернётся (раздел 3.8) — только с исправлениями из 6.4.

#### 6.3 Alpha-обучение (основной путь)

1. **Метки**: numba-реализация triple-barrier (с 60M итераций Python → < 1 с). Барьеры в ATR-единицах. Три горизонта × long/short → 6 целей; один multi-output или 6 моделей — выбрать по CV.
2. **Веса**: sample weights по уникальности меток (среднее число перекрытий) + `scale_pos_weight` или focal-loss для pos_rate 2–3 %.
3. **Кросс-валидация**: purged k-fold (k=5) с embargo = H баров, фолды по времени, не по бумагам; walk-forward рефит ежемесячно; frozen holdout 6 мес.
4. **Целевая метрика подбора**: не AUC, а **net return верхнего дециля после комиссий** и precision@k; AUC/AP/Brier/ECE — диагностика.
5. **Гиперпараметры**: Optuna по LightGBM (`num_leaves`, `min_data_in_leaf`, `feature_fraction`, `lambda_l2`, `learning_rate`) с CV-objective из п. 4; 50–100 трайлов — секунды каждый. Все трайлы учитываются в Deflated Sharpe.
6. **Регуляризация признаков**: отбор по стабильности SHAP между фолдами; монотонные ограничения, где физически оправдано (например, edge ↑ при RVol ↑ в окне пробоя).
7. **Калибровка**: isotonic на out-of-fold предсказаниях; хранить калибратор с моделью.
8. **Размер модели**: заменить эвристику «по числу тикеров» на правило «параметры/листья ≤ N_samples / 50» + выбор по CV. Для нейросети — то же через early stopping по OOF.
9. **Кэш**: панель фич → parquet (`features/v4/ticker=X/year=Y`), метки → parquet рядом; `build-features` отдельной командой; обучение читает parquet, не считает заново.
10. **GPU**: LightGBM `device=gpu` опционально; основной выигрыш — CPU-параллелизм (12 потоков) и numba.

#### 6.4 Если RL сохраняется как execution-слой

1. **Инвариантность к корзине**: per-asset encoder с общими весами (MLP/GRU на фичи одной бумаги) → pooling/attention между бумагами → веса. Число бумаг не фиксировано, obs не плоский.
2. **Action head**: Dirichlet (или softmax с cash-логитом) вместо клипнутого Gaussian — веса сразу на симплексе, без мёртвых зон.
3. **Reward**: только \(\Delta\log\text{equity}\) − λ·CVaR-штраф. Никаких hit-бонусов, rung, terminal-целей.
4. **Старты**: равномерно по всей истории. Curriculum удалить.
5. **Нормализация**: `VecNormalize` фризить после warm-up; при resume не переучивать obs_rms.
6. **Сеть**: S/M (`128–256`), weight decay, dropout 0.1; XL удалить из auto.
7. **PPO-параметры под 10m бары**: γ под горизонт (H=54 → γ≈0.98), `n_steps` ≥ 2048/env, target-KL early stop, линейное затухание LR, 3 сида на конфиг.
8. **Селекция**: по walk-forward Sharpe на val (≥ 20 эпизодов), не по 3 эпизодам ret.
9. **Throughput**: `SubprocVecEnv` на 10–12 процессов (ожидание ×5–8 к fps), векторизовать env step (numpy по всем тикерам сразу), `device=cpu` для MLP (SB3 сам об этом предупреждает). `training_time` конвертировать через **измеренный** fps калибровочного прогона 60 с, а не константу.

#### 6.5 Профили (конфиги и Docker)

- Конфиги: три схемы Pydantic — `DataConfig`, `AlphaConfig`, `PortfolioConfig`; `TrainConfig` с 80 полями удаляется. Валидация при загрузке, версия схемы в JSON.
- Компоуз-профили: `data` (build-features), `alpha` (train-alpha + CV-отчёт), `eval` (walk-forward), `paper` (VirtualBroker). Профили `day-gate`, `pipeline`, `dump-day-rets`, `universal` удаляются.
- Dockerfile: lightgbm, scikit-learn, joblib, numba, mlflow — в образ. Никаких `uv pip install` в `command`.
- Таймбокс обучения задаётся в шагах/итерациях, а время — выводится из калибровки и пишется в манифест прогона.

#### 6.6 Профилирование и мониторинг обучения

- `cProfile`/`py-spy` по env-step и feature-build при каждом крупном изменении; fps и время этапов — в манифест и MLflow.
- Для alpha: время build-features, время CV, OOF-метрики по фолдам, PSI train→val→holdout, кривые калибровки, SHAP top-20.
- Для RL (если есть): fps, approx_kl, clip_fraction, explained_variance, entropy, eval-Sharpe; алерт при KL-взрыве.
- MLflow вместо TensorBoard как единый реестр прогонов и артефактов.

### 6.7 Ожидаемый эффект

| Что | Было | Цель |
|---|---|---|
| Время получить честную оценку модели | часы PPO | минуты (LGBM CV на parquet) |
| Воспроизводимость | сид + случайный curriculum | детерминированный parquet + манифест |
| Переносимость на новые бумаги | переобучение | zero-shot (фичи без ticker-id) |
| Метрика селекции | hit10 на 3 эпизодах | net-return дециля / walk-forward Sharpe |
| Число ручных порогов | ~30 | 0 в решающем ядре (лимиты риска — явные, не обученные) |

## 7. Ворота перед реальными деньгами (неизменяемые)

1. Holdout и walk-forward 2+ лет без плеча: Sharpe ≥ 1.5, maxDD < 20 %, DSR > 0.
2. Плечо выбрано по Monte Carlo просадок, а не по желаемой доходности.
3. Paper 2–3 мес ≈ backtest (±30 %).
4. Старт 10–20 % капитала.

Если ворота 1 не проходят — система **не** идёт дальше, и это нормальный результат: он сэкономит деньги. Текущие цифры (alpha AUC 0.83 на холдауте) говорят, что edge есть; задача фаз B–D — превратить его в Sharpe.
