# Note torch · two-stage (edge → safe)

Бумага: **MTLR, AFKS, MAGN, RUAL, AFLT** (N=5, slots=3)
fee **0.0004** + slip **0.0008**
device `cuda` · stage1=56 stage2=36 · conf=0.05 · sticky=162
bars train/val/ho: 78857 / 8762 / 21905
diagnosis: deep_drawdown

## Val / tail

| Метрика | Значение |
|---------|----------|
| Ret | 9.68% |
| Sharpe | 0.88 |
| Max DD | -14.81% |
| Trades | 25 |

## Holdout

| Метрика | Значение |
|---------|----------|
| Ret | **36.87%** |
| Sharpe | **0.75** |
| Max DD | **-38.41%** |
| Сделок | 121 |
| Active | 100.00% |
| Eq Buy&Hold | -42.26% |
| Приемлемо | **нет** |

Alt conf=0.05: ret=36.87% dd=-38.41%
