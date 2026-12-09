# traider

MOEX **alpha → portfolio** (LightGBM) + **single-ticker RL** (Gymnasium / SB3 / sb3-contrib).

## Flow

### Alpha (multi-ticker)
1. `screen-universe` — liquid tickers  
2. `build-features` — feature store v4  
3. `train-alpha` — purged CV LightGBM + holdout report  
4. `backtest-alpha` — holdout e2e (scores → weights → SimBroker → equity)

### RL (one ticker, ≥10 agents)
1. `train-rl-sweep` — QRDQN / DQN / PPO / RecurrentPPO roster on SBER  
2. `backtest-rl` — holdout equity for a policy zip  
3. UI `/rl` — one-tap train + leaderboard (no manual forms)

## Configs

| File | Role |
|------|------|
| `configs/data.json` | data / universe knobs |
| `configs/alpha.json` | alpha train |
| `configs/portfolio.json` | e2e portfolio (incl. leverage) |
| `configs/universe_liquid.json` | screened tickers |
| `configs/rl_sber.json` | single-ticker RL sweep |

## Docker only

```bash
docker build -t traider:latest .
docker compose -f docker-compose.web.yml --profile build run --rm web-build
docker compose -f docker-compose.web.yml up -d
docker compose -f docker-compose.train.yml --profile rl run --rm train-rl-smoke
docker compose -f docker-compose.train.yml --profile rl run --rm train-rl-sweep
```

- UI: http://localhost:38417 — Live / Auto / **RL** / Pipeline / Sim / Models / Data / Admin  
- API: http://localhost:29173/api/health
