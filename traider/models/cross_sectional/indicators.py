"""Causal OHLCV indicators evaluated on the completed session."""
from __future__ import annotations

import numpy as np
import pandas as pd

INDICATOR_NAMES = (
    "ema_spread_20_50", "ema_distance_20", "ema_distance_50",
    "macd_histogram", "rsi_14", "stochastic_14", "atr_14",
    "adx_14", "directional_movement_14", "bollinger_position_20",
    "bollinger_width_20", "donchian_position_55", "drawdown_120",
    "money_flow_14", "signed_turnover_20", "turnover_surge_5_20",
    "lower_semivolatility_20", "market_correlation_60",
)


def _ratio(numerator: pd.DataFrame, denominator: pd.DataFrame) -> pd.DataFrame:
    return numerator / denominator.where(denominator.abs().gt(1e-12))


def _wilder(frame: pd.DataFrame, period: int) -> pd.DataFrame:
    return frame.ewm(alpha=1 / period, min_periods=period, adjust=False, ignore_na=True).mean()


def technical_indicators(
    high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, turnover: pd.DataFrame,
) -> list[pd.DataFrame]:
    """Return bounded or scale-adjusted indicators in INDICATOR_NAMES order."""
    previous_close = close.shift(1)
    change = close - previous_close
    daily = _ratio(change, previous_close)
    ema20 = close.ewm(span=20, min_periods=20, adjust=False).mean()
    ema50 = close.ewm(span=50, min_periods=50, adjust=False).mean()
    macd = (
        close.ewm(span=12, min_periods=12, adjust=False).mean()
        - close.ewm(span=26, min_periods=26, adjust=False).mean()
    )
    histogram = macd - macd.ewm(span=9, min_periods=9, adjust=False).mean()
    gain, loss = _wilder(change.clip(lower=0), 14), _wilder((-change).clip(lower=0), 14)
    rsi = _ratio(gain - loss, gain + loss)

    recent_low = low.rolling(14, min_periods=14).min()
    recent_high = high.rolling(14, min_periods=14).max()
    true_range = pd.DataFrame(
        np.maximum.reduce([
            (high - low).to_numpy(), (high - previous_close).abs().to_numpy(),
            (low - previous_close).abs().to_numpy(),
        ]),
        index=close.index, columns=close.columns,
    )
    atr = _wilder(true_range, 14)
    up, down = high.diff(), -low.diff()
    plus_move = up.where((up > down) & up.gt(0), 0).where(up.notna() & down.notna())
    minus_move = down.where((down > up) & down.gt(0), 0).where(up.notna() & down.notna())
    plus_di, minus_di = _ratio(_wilder(plus_move, 14), atr), _ratio(_wilder(minus_move, 14), atr)
    directional = _ratio(plus_di - minus_di, plus_di + minus_di)

    mean = close.rolling(20, min_periods=20).mean()
    std = close.rolling(20, min_periods=20).std()
    donchian_low, donchian_high = low.rolling(55, min_periods=55).min(), high.rolling(55, min_periods=55).max()
    typical = (high + low + close) / 3
    money_direction = np.sign(typical.diff())
    signed_money = (money_direction * turnover).rolling(14, min_periods=14).sum()
    traded_money = (money_direction.abs() * turnover).rolling(14, min_periods=14).sum()
    signed_turnover = (np.sign(change) * turnover).rolling(20, min_periods=20).sum()
    turnover20 = turnover.rolling(20, min_periods=20).mean()

    return [
        _ratio(ema20 - ema50, close), _ratio(close - ema20, ema20), _ratio(close - ema50, ema50),
        _ratio(histogram, close), rsi, _ratio(close - recent_low, recent_high - recent_low) - 0.5,
        _ratio(atr, close), _wilder(directional.abs(), 14), directional,
        _ratio(close - mean, std).clip(-5, 5), _ratio(4 * std, mean),
        _ratio(close - donchian_low, donchian_high - donchian_low) - 0.5,
        _ratio(close, close.rolling(120, min_periods=90).max()) - 1,
        _ratio(signed_money, traded_money),
        _ratio(signed_turnover, turnover.rolling(20, min_periods=20).sum()),
        _ratio(turnover.rolling(5, min_periods=5).mean(), turnover20) - 1,
        daily.clip(upper=0).pow(2).rolling(20, min_periods=15).mean().pow(0.5),
        daily.rolling(60, min_periods=40).corr(daily.median(axis=1)),
    ]
