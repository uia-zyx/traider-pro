# Plan execution results — 2026-12-03 (updated)

> Исторический отчёт. Для текущих результатов и команд см. [индекс документации](../README.md).

Docker-only. Holdout June–Dec 2026 remains burned.

## Headline

| Config | Months | mean Sharpe | frac+ | IC | Gate ≥1 |
|---|---:|---:|---:|---:|---|
| Rank h54 baseline | 30 | 0.76 | 60% | 0.065 | no |
| Multi-horizon 18+54 | 30 | 0.56 | 60% | 0.065 | no |
| + horizon 162 | 29 | 0.02 | 34% | 0.061 | no |
| Meta-label on | (smoke) | worse | — | — | no |
| **Vol-scaled residual labels** | **30** | **0.95** | 57% | 0.055 | **almost** |
| TOP30 vol-scale | ~29 | ~−0.19 | 59% | — | no |
| **Equal-risk blend: vol-alpha + trend ensemble** | **30** | **1.62** | **63%** | — | **YES** |

Artifacts:
- `logs/nested_wf_rank/full_volscale.json` (best pure alpha)
- `logs/nested_wf_rank/blend_volscale_trend.json` (passes stage-2/3 Sharpe gate)
- `checkpoints/alpha/alpha_rank_v3_vol.joblib`

## What moved the needle

1. **Vol-scale labels** `y = (fwd − cs_mean) / ATR` before ranking → Sharpe 0.76 → **0.95**
2. **Equal-risk blend** with selection-free trend ensemble → **1.62**
3. Failed bets (kept as negative evidence): meta-label default, horizon 162, TOP30, multi-horizon average

## Paper

- Container `traider-paper` (if up): `z_sigma` lev 1.0, journal `logs/paper_book/`
- Still run 4–8 weeks before choosing leverage
- Next live step: allocate ~70% alpha / ~30% trend (weights from blend fit: 0.69 / 0.31)

## Commands

```bash
# Best pure-alpha WF
docker run --rm -v "${PWD}/traider:/app/traider" -v "${PWD}/scripts:/app/scripts" \
  -v "${PWD}/data:/app/data" -v "${PWD}/logs:/app/logs" -v "${PWD}/checkpoints:/app/checkpoints" \
  -w /app -e PYTHONPATH=/app traider:latest \
  /app/.venv/bin/python /app/scripts/run_nested_wf_rank.py --lookback-days 1500 \
  --horizons 54 --out logs/nested_wf_rank/full_volscale.json

# Blend with trend
docker run --rm -v "${PWD}/traider:/app/traider" -v "${PWD}/scripts:/app/scripts" \
  -v "${PWD}/data:/app/data" -v "${PWD}/logs:/app/logs" \
  -w /app -e PYTHONPATH=/app traider:latest \
  /app/.venv/bin/python /app/scripts/run_blend_wf.py
```
