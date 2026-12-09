# Данные

## Источники

1. **Backup parquet** — `data/moex_universe_backup/parquet/{TICKER}_10m.parquet` (если есть).
2. Иначе **MOEX ISS** candles API (`traider/data/moex.py`).

Интервал по умолчанию: **10 минут**. Lookback: `moex_lookback_days` (default 2 года).

## Фичи (`features.py`)

На каждый бар строится матрица (T, 22): OHLCV, ATR/ADX/RSI, BB, Stoch, MACD, HTF trend, style entry/exhaustion.

Стиль акции (`Style`) влияет на `entry_signal` (conservative / growth / cyclical / speculative).

Относительные `feature_*` колонки кладутся в DataFrame для env.

## Сплит

`train | sim | val` (хронология):

- **train** — основная история;
- **sim** — сегмент перед val (не самый тихий хвост);
- **val** — самый новый кусок.

Длины: `sim_bars`, `val_bars` (default 3000).

## Кэш

```text
data/portfolio_{TICKERS}_i{interval}_{tag}_n{N}/
  train/{TICKER}.pkl
  sim/{TICKER}.pkl
  val/{TICKER}.pkl
  _ready.flag
```

`feature_cache_tag` в конфиге / JSON сбрасывает кэш при смене логики.

```python
trainer.prepare(force=True)  # пересобрать
```

## Масштаб 30+ акций

`Universe.from_tickers([...30...])` — env и dataset уже принимают произвольный N.  
Учти: obs растёт как `O(N * n_features)`, PPO MLP станет тяжелее; при необходимости позже — shared encoder / тикер-эмбеддинги.
