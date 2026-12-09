# RL top-30 GPU sweep — results

> Исторический отчёт. Для текущих результатов и команд см. [индекс документации](../README.md).

Stamp: `20261130_180357`. Device: CUDA (RTX 4060). Agents: 60 (2 × 30). Scale: 0.25.

## Headline

| Book | Holdout | Ann | Notes |
|---|---:|---:|---|
| Portfolio (21/30 sleeves after val filter) | **−16.3%** | −29.6% | Sharpe −2.60 |
| Prior top-10 portfolio | +13.4% | +28.3% | better |
| Equal-weight buy&hold (sleeves) | −9.7% | — | |

GPU run finished, but **portfolio is worse than the previous 10-ticker book**. Val→test selection did not transfer: several sleeves with weak/negative validation still hurt the equal-weight book; a few outliers (e.g. PLZL `ppo_bal` +67.6% test) inflate single-name scores without saving the portfolio.

## Best test sleeves (selected per ticker)

Notable: PLZL +67.6%, LKOH +8.3%, RUAL +8.1%, OZON +7.8%. Many others negative.

Artifacts: `checkpoints/rl/leaderboard.json`, `portfolio_best.json`.
