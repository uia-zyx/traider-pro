# Lab alpha-first redesign — 2026-12-03

## Decision

Primary Lab flow = **rank-alpha (vol-scaled) → nested walk-forward → optional trend blend**.
RL per-ticker sweep is demoted (not shown as the default train path).

## Wizard

1. **Данные** — universe tickers  
2. **Оценка** — lookback / holdout cut (burned window noted)  
3. **Обучение** — train rank model + run nested WF quality check  

## KPIs (not single-ticker 540%)

- Readiness 0–100 (from WF Sharpe, frac+, IC, n_folds)  
- Mean WF Sharpe  
- Rank IC (CV / holdout)  

## Charts

- Fold IC bars  
- Monthly WF Sharpe strip  
- Readiness gauge  
- Capital = concatenated test-month equity when available  

## API

- `GET /api/lab/quality` — latest WF + model meta + readiness  
- Jobs: `train_alpha_rank`, `nested_wf_rank`  
