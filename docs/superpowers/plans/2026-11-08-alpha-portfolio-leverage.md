# Plan: Drop prior, Optuna LGBM, e2e holdout backtest, shorts + leverage MC

> **Goal:** Finish the four remaining v3 deliverables and launch training.  
> **Branch:** `feat/universal-trading-v2`

## File map

| File | Role |
|---|---|
| `traider/env/portfolio.py` | Remove `_signal_prior` path; agent/weights only |
| `tests/test_portfolio_prior.py` | Replace with agent-only / cash tests |
| `traider/alpha/optuna_lgbm.py` | Optuna over LGBM; objective = CV top-decile net |
| `traider/alpha/train_v2.py` | Accept best params; `--optuna` hook |
| `traider/portfolio/engine.py` | Long+short weights; leverage scale |
| `traider/portfolio/leverage_mc.py` | Monte Carlo on trades → leverage / DD |
| `traider/backtest/alpha_e2e.py` | Score holdout with alpha → portfolio → equity |
| `traider/cli.py` | `train-alpha --optuna`, `backtest-alpha` |
| `configs/train_alpha_v2.json` | Optuna knobs |
| `docker-compose.train.yml` | `train-alpha-optuna`, `backtest-alpha` services |

## Task 1: Remove `_signal_prior` from env

1. In `step()`, set `desired = agent` (EMA + deadband only); never call `_signal_prior`.
2. Delete `_signal_prior`, `_compute_signal_bias`, lock/switch helpers, impulse gates (or leave unused and unused-import clean).
3. Default `signal_prior_mix=0` in config; ignore if present.
4. Rewrite `tests/test_portfolio_prior.py` → agent rebalance / missing-bar mask.
5. Verify: `pytest tests/test_portfolio_prior.py tests/test_align.py`.

## Task 2: Optuna LightGBM

1. Add `optuna_lgbm.py`: suggest `num_leaves`, `min_data_in_leaf`, `feature_fraction`, `learning_rate`, `lambda_l2`, `bagging_fraction`.
2. Objective: mean **top_decile_net** across purged CV folds (not AUC).
3. After search, refit with best params via `train_alpha_v2`.
4. CLI: `traider train-alpha -c … --optuna --n-trials 40`.
5. Docker: profile job `train-alpha-optuna`.
6. Launch training unattended.

## Task 3: E2E holdout backtest

1. Load `alpha_v2.joblib` (+ calibrator).
2. For each ticker in holdout window: build features → predict proba.
3. `backtest_alpha_portfolio` → equity parquet + metrics JSON under `logs/backtest_alpha_holdout/`.
4. CLI: `traider backtest-alpha --model checkpoints/alpha/alpha_v2.joblib --holdout-months 6`.
5. Acceptance: report ret/sharpe/maxDD/n_trades; top-decile edge should survive portfolio frictions.

## Task 4: Shorts + Monte Carlo leverage

1. PortfolioEngine: allow negative weights when `p < 1 - enter_th` (short edge); gross/net caps.
2. SimBroker: support selling short (negative shares) with fee; borrow fee param.
3. `leverage_mc.py`: bootstrap trade PnLs → equity paths → pick leverage so P(DD≥50%) ≤ target.
4. Wire leverage scale into e2e backtest report (`suggested_leverage`, `levered_cagr_band`).
5. Test: short weight path + MC returns finite leverage.

## Execution order

1 → 2 (launch Optuna) → 3 (e2e on current or Optuna-best model) → 4 (MC on e2e trades).

## Status (2026-11-08)

- [x] Task 1: `_signal_prior` removed; agent-only env tests pass
- [x] Task 2: `optuna_lgbm.py` + CLI `--optuna` + docker `train-alpha-optuna` (running)
- [x] Task 3: `backtest/alpha_e2e.py` + CLI `backtest-alpha` + docker service
- [x] Task 4: long/short engine + SimBroker shorts + `leverage_mc` wired into e2e
- [x] Pytest: `test_portfolio_prior` + `test_portfolio_shorts_mc` + `test_align` → 10 passed
- [ ] Optuna 40 trials → `checkpoints/alpha/alpha_v2_optuna.joblib`
- [ ] Holdout e2e after Optuna → `logs/backtest_alpha_holdout/e2e_metrics.json`

## Done when

- Env has zero prior calls in `step`.
- Optuna study written + best model `alpha_v2_optuna.joblib`.
- Holdout e2e JSON exists with equity curve.
- MC report suggests leverage with DD constraint.
