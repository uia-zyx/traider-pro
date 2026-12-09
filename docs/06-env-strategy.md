# PortfolioEnv и стратегия

## Среда

`traider/env/portfolio.py` — long-only портфель на N тикерах.

| | |
|---|---|
| Action | `Box(0, 1)^N` — желаемые веса |
| Остаток `1 - sum(w)` | кэш |
| Reward | log-return капитала × scale + terminal бонусы за +10%/+40% |
| Исполнение | через `SimBroker` |

## Нормализация экшенов

1. clip в `[0, 1]`, мелкие веса `< 0.04` → 0;
2. если сумма > 1 — нормализация;
3. EMA сглаживание (анти-шум PPO);
4. deadband — не ребалансить крошечные Δw (экономия комиссий);
5. mix с **signal prior** (`signal_prior_mix`).

## Sticky leader prior + fast switch (каузальный)

Без look-ahead, только цены от старта эпизода:

1. пока нет имён с mom ≥ ~1.2% — **кэш**;
2. prior раскладывает капитал по **top-k≈3** с положительным momentum, **cap ~45%** на имя (обычно 2–3 позиции);
3. sticky primary усиливает лидера, но не убивает #2/#3;
4. **switch** primary после min hold; **unlock** при глубокой просадке;
5. non-empty prior полностью задаёт веса (PPO не шумит по пустым рукавам).

## Окна эпизодов

- `episode_len` default **2500** баров 10m ≈ **1.5–2 мес сессии** — на более коротком «календарном месяце» в выборке почти нет окон BH ≥ +40%.
- Train/sim biased к окнам, где best-stock BH ≥ `min_bh_window` (10%), чаще mid ≥10% и elite ≥40%.
- Eval использует **тот же** протокол (`n_episodes`), а не один прогон с бара 0 по всему хвосту.

## Reward (кратко)

- шаг: `log(equity_t / equity_{t-1}) * reward_scale`;
- штраф за комиссии/turnover;
- лёгкий align с текущими сигналами;
- в конце эпизода бонусы за достижение `target_ret_10` / `target_ret_40`.
