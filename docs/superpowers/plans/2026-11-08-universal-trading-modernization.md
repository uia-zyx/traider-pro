# Universal Trading Architecture Modernization

> **Goal:** System that runs months/years, stays in cash most of the time, catches 2–10% moves, compounds into large equity. Target annual return **100–500%** via measured edge + controlled leverage (not reward hacking).

**Branch:** `feat/universal-trading-v2`  
**Target metrics (money-ready):** holdout Sharpe ≥ 1.5 unlevered → then size to 100–500% with half-Kelly; max DD gated; 2–3 months paper ≈ backtest.

---

## Diagnosis (current system)

| Symptom | Cause |
|---|---|
| +4.9% Mar→Nov continuous; −45% Sep→Nov | Prior-dominated PPO (`signal_prior_mix≈0.96`); hand thresholds overfit to MVID/SMLT spikes |
| Months of zero activity | Day-gate / cash bias without short book |
| Train metrics ≠ live | Curriculum picks top BH windows; Optuna on same eval period |
| Basket-locked model | Flat obs `N×F`; styles hand-labeled |
| Silent misalignment | `iloc[-min_len:]` joins tickers by row, not timestamp |

---

## Target stack (5 layers)

1. **Data** — liquid MOEX 80–120 names + index/FX/oil; multi-TF; time-aligned Parquet; relative features only.
2. **Alpha** — per-name model (LightGBM → transformer) predicting P(hit +X before −Y) via triple-barrier; cross-sectional rank; no hand styles.
3. **Regime** — learned risk-on fraction of capital (replace `signal_bias` / `market_calibrate` / day_gate).
4. **Risk / sizing** — ATR stop, breakeven, scale-out + trail, vol/Kelly size, portfolio caps, kill-switch. Shared by sim / virtual / live.
5. **Execution (optional RL)** — only after layers 1–4 beat baseline; log-growth − CVaR reward; no target-hit bonuses; uniform window sampling.

**Leverage policy:** size from measured Sharpe (half-Kelly); futures/shorts required for 100%+; hard DD circuit breaker.

---

## Stage 0 — Honest baseline

- [x] Fix temporal alignment — `traider/data/align.py`
- [x] Frozen holdout last N months in train splits — `traider/data/holdout.py` + dataset
- [x] Walk-forward eval CLI — `traider walk-forward`
- [x] Smoke baseline Sep–Nov; full baseline job via compose profile `eval`
- [x] SimBroker liquidity + spreads
- [x] Tests

## Stage 1 — Data & features

- [x] Liquid universe screen from backup — `traider screen-universe`
- [x] Feature leakage smoke test
- [ ] Index/FX/oil + HTF cross-sectional rank pack (next iteration)
- [x] Parquet backup already used as feature source path

## Stage 2 — Alpha model

- [x] Triple-barrier labels — `traider/alpha/labels.py`
- [x] Pooled LightGBM/HGB trainer + holdout metrics — `traider train-alpha`
- [ ] Meta-labeler second stage
- [ ] Transformer only if beats LGBM OOS

## Stage 3 — Regime + risk

- [x] Regime capital fraction — `traider/risk/regime.py`
- [x] Position manager (ATR stop/BE/scale/trail/kill) — `traider/risk/position.py`
- [ ] Wire into live VirtualBroker path end-to-end

## Stage 4 — Optional RL polish

- [x] Config `train_15_universal_v2.json` (lower prior_mix, holdout, resume 3m70)
- [ ] Drop prior entirely once alpha+risk beats it on holdout

## Stage 5 — Longevity ops

- [x] Champion/challenger promote stub — `traider/ops/retrain.py`
- [ ] PSI / calibration monitors

## Stage 6 — Cleanup

- [x] Archive `scripts/_*.py` → `scripts/_archive/`
- [x] Alpha + universal compose profiles
- [x] Leakage / align / labels tests

---

## Commands (Docker)

```bash
# liquid universe + alpha
docker compose -f docker-compose.train.yml --profile alpha run --rm screen-universe
docker compose -f docker-compose.train.yml --profile alpha run --rm train-alpha

# PPO continue (GPU)
docker compose -f docker-compose.train.yml --profile universal up train-universal

# full walk-forward baseline
docker compose -f docker-compose.train.yml --profile eval run --rm walk-forward-baseline
```

## Staging gates before real money

1. Unlevered holdout Sharpe ≥ 1.5, maxDD < 20%, no 3 losing months in a row  
2. Apply leverage via Monte-Carlo on shuffled trades → pick 100–500% band with DD tolerance  
3. 2–3 months paper: live vs backtest gap ≤ 30%  
4. Live: start 10–20% capital, scale on confirmation  
