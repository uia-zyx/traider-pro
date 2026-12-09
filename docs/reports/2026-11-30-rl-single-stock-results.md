# RL single-stock results — 2026-11-30

> Исторический отчёт. Для текущих результатов и команд см. [индекс документации](../README.md).

## Summary

Integrated **single-ticker RL** into `traider_pro` end-to-end (Docker-only runtime):

- Gymnasium env + **Stable-Baselines3 / sb3-contrib** (QRDQN, DQN, PPO, RecurrentPPO)
- Sweep of **10 distinct agents** on **SBER only**
- API jobs + simple mobile UI at `/rl` (no free-text forms)
- Web stack up: UI http://localhost:38417 · API http://localhost:29173

**Best smoke holdout (6m):** `qrdqn_lev5` — **+10.3%** total (~**+21.4% ann**), Sharpe 0.55, max DD −25.7%, leverage 5×.  
This is a short-timestep smoke (`timesteps_scale=0.15`), not a claim of 500%/yr.

> **Correction (2026-11-30, after code review):** do not read the number above as a found edge.
> The agents were barely trained (DQN/QRDQN target network never synced, PPO had 4 updates),
> the winner is the max of 10 picked on the same holdout it is reported on, and nominal 5×
> leverage is ~1× long / 5× short in the current env. See
> [`docs/superpowers/plans/2026-11-30-rl-training-architecture.md`](../superpowers/plans/2026-11-30-rl-training-architecture.md).

## What was built

| Area | Change |
|------|--------|
| `traider/rl/` | features, Gymnasium env, algo registry, train, backtest, sweep |
| CLI | `train-rl`, `train-rl-sweep`, `backtest-rl` |
| API | job types `train_rl` / `train_rl_sweep` / `backtest_rl`; `/api/models/rl/leaderboard`; `rl: true` |
| UI | `/rl` — one-tap train, leaderboard, equity, backtest best |
| Docker | image `traider:latest` with CPU/CUDA torch + SB3; compose profiles `rl`, `build` |
| Tests | `tests/test_rl_env.py`, `tests/test_rl_algorithms_roster.py` (3 passed in Docker) |

## Agent roster (smoke sweep)

Stamp: `20261129_213817` · ticker **SBER** · interval 60m · holdout 6m · ~6–7.5k timesteps/agent

| Rank | Agent | Algo | Lev | Holdout ret | Ann | Max DD | Sharpe | Trades |
|------|-------|------|-----|-------------|-----|--------|--------|--------|
| 1 | qrdqn_lev5 | qrdqn | 5 | **+10.3%** | +21.4% | −25.7% | 0.55 | 148 |
| 2 | qrdqn_bal | qrdqn | 1 | −2.5% | −4.8% | −8.8% | −0.30 | 200 |
| 3 | qrdqn_wide | qrdqn | 1 | −4.7% | −9.1% | −13.5% | −0.60 | 192 |
| 4 | qrdqn_fast | qrdqn | 1 | −7.7% | −14.6% | −7.7% | −1.99 | 94 |
| 5 | dqn_bal | dqn | 1 | −8.2% | −15.5% | −9.7% | −1.07 | 396 |
| 6 | ppo_bal | ppo | 1 | −8.2% | −15.6% | −14.9% | −1.04 | 188 |
| 7 | rppo_lev2 | rppo | 2 | −8.8% | −16.7% | −24.5% | −0.51 | 1 |
| 8 | rppo_mem | rppo | 1 | −13.8% | −25.5% | −24.3% | −0.90 | 61 |
| 9 | ppo_lev3 | ppo | 3 | −26.5% | −45.7% | −29.4% | −2.29 | 282 |
| 10 | dqn_lev2 | dqn | 2 | −28.6% | −48.7% | −32.2% | −1.31 | 459 |

Leaderboard: `checkpoints/rl/leaderboard.json`

## UI

- Route `/rl`, nav **RL**
- Mobile-first: ticker badge from config, **Обучить** / **Бэктест**, stats, equity, agent list
- No manual ticker/hyperparameter typing — wired to `configs/rl_sber.json` + jobs SSE

## Research toward ~500%/yr (honest)

500%/yr means ~6× capital per year (~0.71% net/day compounded). Sustaining that from **one liquid name** after costs is not a credible base-case target — treat it as a stress aspiration. Prefer ≥2y unlevered walk-forward evidence (Sharpe roughly ≥1.5–2, controlled DD) before sizing leverage.

Ranked next levers (from research pass):

1. **Alpha-first hybrid** — LightGBM edge; RL only for timing/size vs `PortfolioEngine`  
2. **Multi-market context** — IMOEX / SBERP / FX / rates, not SBER OHLCV alone  
3. **Multi-timeframe / multi-horizon** targets with causal HTF features  
4. **Nested walk-forward ensembles** — rank by net Sharpe/Calmar, not max holdout  
5. **Continuous risk-scaled exposure** instead of discrete `{-L,0,+L}`  
6. **Regime-conditioned sizing** (vol/DD-aware), not raw 5–8× always-on  
7. **Distributional RL** (QRDQN quantiles / log-equity+CVaR reward)  
8. **Richer execution model** — spread, borrow, financing, participation caps aligned with `SimBroker`

Repo hooks: `traider/rl/{features,env,train,sweep}.py`, `traider/alpha/*`, `traider/eval/` walk-forward, `portfolio/leverage_mc.py`.

Known risks already visible in smoke: holdout winner selection, fee/reward double-count risk, high-leverage DD, turnover extremes.

## Docker commands used

```bash
docker build -t traider:latest .
docker compose -f docker-compose.web.yml --profile build run --rm web-build
docker compose -f docker-compose.web.yml up -d
docker compose -f docker-compose.train.yml --profile rl run --rm train-rl-smoke
```

## Worklog

1. Replaced removed RL with clean SB3/sb3-contrib stack (no hand-rolled NumPy DQN)  
2. Integrated CLI / jobs / models / meta / Vue `/rl`  
3. Built image, unit-tested in Docker, smoke-trained 10 agents, brought up API+UI  
4. Parallel agents: UI bugfixes, mobile nav, return-research notes  

## Next steps

- Run full `train-rl-sweep` without `timesteps_scale`  
- Surface leaderboard auto-refresh after job completion more tightly  
- Optional: confirm dialogs / Live book-click fixes if not already merged by UI agent  
- Compare best RL vs LightGBM holdout on overlapping window  
