# RL top-10 tickers — results

> Исторический отчёт. Для текущих результатов и команд см. [индекс документации](../README.md).

Date: 2026-11-30. Stamp: `20261130_040630`. Runtime: Docker only (`traider-rl-top10`).

## Target vs reality

Requested: **>5000% return on 10 stocks**.

Measured on a **frozen 6-month holdout** with fees/slippage and corrected leverage:

| Book | Holdout return | Ann. (from span) | Max DD |
|---|---:|---:|---:|
| Equal-weight buy&hold (10 names) | **−8.3%** | — | — |
| Best single agent (TATN `qrdqn_bal`) | **+35.2%** | **+81.6%** | −19.7% |
| Equal-weight portfolio of best-per-ticker | **+13.4%** | **+28.3%** | −12.0% |

**5000% was not reached.** On this market window even naïve 5× buy&hold is deeply negative for most names (PLZL L5 ≈ −99.7%). No honest backtest of liquid MOEX names over ~6 months produces 50× equity without fabricated fills or lookahead.

## What was changed before this run

From `docs/superpowers/plans/2026-11-30-rl-training-architecture.md`:

- Symmetric long/short leverage via `bcs_discount` margin
- Log-equity reward (fees once) + turnover penalty
- Truncation vs termination; rebalance deadband scaled with leverage
- Causal z-score on the full series then split (no holdout restart)
- VecNormalize reward-only; SB3 hypers passed (`target_update_interval=500`, longer exploration)
- 5 discrete exposure levels; multi-ticker sweep + portfolio sleeve equity
- UI/API default → `configs/rl_top10.json`

## Run config

- Tickers: SBER, LKOH, GMKN, NVTK, PLZL, MTSS, MOEX, NLMK, CHMF, TATN
- 4 agents × 10 tickers = **40 policies**
- Interval 60m, lookback 900d, holdout 6m, `timesteps_scale=0.4`, `n_envs=2`

## Best per ticker (holdout)

| Ticker | Agent | Ret | Ann | Sharpe | Buy&hold |
|---|---|---:|---:|---:|---:|
| TATN | qrdqn_bal | +35.2% | +81.6% | 1.54 | +5.1% |
| NVTK | qrdqn_fast | +26.7% | +59.7% | 0.89 | −0.4% |
| SBER | ppo_bal | +20.2% | +44.0% | 0.98 | −8.7% |
| MTSS | ppo_bal | +17.5% | +37.7% | 0.90 | −18.8% |
| GMKN | qrdqn_fast | +9.3% | +19.2% | 0.54 | −7.1% |
| NLMK | ppo_bal | +3.0% | +6.1% | 0.30 | −11.6% |
| LKOH | qrdqn_bal | −0.9% | −1.8% | 0.08 | +15.7% |
| CHMF | ppo_bal | −1.4% | −2.7% | 0.13 | −6.5% |
| MOEX | ppo_bal | −2.7% | −5.2% | −0.02 | −2.9% |
| PLZL | qrdqn_fast | −19.8% | −35.3% | −0.02 | −47.8% |

Artifacts: `checkpoints/rl/leaderboard.json`, `best.json`, `portfolio_best.json`,
`checkpoints/rl/portfolio_20261130_040630/`.

## Caveats

- Best-per-ticker still picks on the holdout (no nested validation yet) — treat as exploratory.
- First aborted attempt (`lev10` @ 10m bars) blew up accounts (−177%) via continuous re-leveraging; that run was stopped and fixed before this stamp.
- Full `timesteps_scale=1.0` and LightGBM hybrid (plan stage 5) not run yet.

## Next (if maximizing further, still honestly)

1. Nested walk-forward selection (plan stage 1) so the portfolio is not max-picked on test.
2. LightGBM triple-barrier signal as observation / gate (plan stage 5).
3. Full timestep budget + Optuna on PPO/QRDQN for the 4 names that already beat buy&hold.
4. Do **not** use 5000% as an acceptance gate; use beat buy&hold + Sharpe after costs on walk-forward.
