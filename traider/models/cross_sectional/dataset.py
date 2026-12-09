"""Daily MOEX panel, close-time inputs, and labels funded at the next open."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from traider.data.moex import load_backup_ohlcv, load_ticker_ohlcv
from traider.models.cross_sectional.indicators import INDICATOR_NAMES, technical_indicators as calculate_indicators

HORIZONS = (2, 5, 15)
PRICE_COLUMNS = ("open", "high", "low", "close", "volume")
FEATURE_NAMES = (
    "return_1", "return_5", "return_20", "return_60", "return_120",
    "open_gap", "intraday_return", "intraday_range", "close_location",
    "relative_volume_20", "log_liquidity_20", "volatility_20", "volatility_60",
    "price_to_high_60", "market_return_5", "market_return_20",
    "market_volatility_20", "market_breadth_60", "relative_momentum_20",
    "relative_momentum_60", "relative_liquidity", "relative_volatility",
)

RL_FEATURE_NAMES = tuple(
    "relative_turnover_20" if name == "relative_volume_20" else name for name in FEATURE_NAMES
) + INDICATOR_NAMES


@dataclass(frozen=True)
class DailyPanel:
    dates: pd.DatetimeIndex
    open: np.ndarray
    close: np.ndarray
    x: np.ndarray
    y: np.ndarray
    breadth: np.ndarray
    momentum: np.ndarray
    coverage: dict


def _last_closed_day() -> pd.Timestamp:
    today = datetime.now(ZoneInfo("Europe/Moscow")).date()
    return pd.Timestamp(today) - pd.Timedelta(days=1)


def _daily(frame: pd.DataFrame) -> pd.DataFrame:
    bars = frame.copy().sort_values("begin")
    bars["date"] = pd.to_datetime(bars["begin"]).dt.normalize()
    bars = bars.dropna(subset=["date"])
    columns = list(PRICE_COLUMNS)
    bars[columns] = bars[columns].apply(pd.to_numeric, errors="coerce")
    if "value" in bars:
        reported = pd.to_numeric(bars["value"], errors="coerce")
        bars["turnover"] = reported.where(np.isfinite(reported) & reported.gt(0))
    else:
        bars["turnover"] = np.nan
    bars["turnover"] = bars["turnover"].fillna(bars["close"] * bars["volume"])
    valid = (bars[["open", "high", "low", "close"]] > 0).all(axis=1) & (bars["volume"] >= 0)
    bars = bars.loc[valid]
    daily = bars.groupby("date").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"), turnover=("turnover", "sum"),
    )
    return daily.loc[daily["volume"] > 0]


def _load_daily(ticker: str, root: Path, end: pd.Timestamp) -> tuple[pd.DataFrame, str]:
    archived_daily = load_backup_ohlcv(ticker, root, interval=24)
    if archived_daily is not None and not archived_daily.empty:
        return _daily(archived_daily), "daily_archive"
    archived_intraday = load_backup_ohlcv(ticker, root, interval=10)
    if archived_intraday is not None:
        cached = _daily(archived_intraday)
        if len(cached) >= 760:
            return cached, "intraday_archive"
    try:
        fetched = load_ticker_ohlcv(
            ticker, interval=24, lookback_days=1_900, data_dir=root,
            date_to=end.date().isoformat(),
        )
    except Exception as error:
        raise ValueError(f"{ticker}: дневная история MOEX недоступна ({error})") from error
    if fetched.empty:
        raise ValueError(f"{ticker}: дневная история MOEX пуста")
    return _daily(fetched), "moex_daily"


def load_panel(
    tickers: list[str], root: Path, *, end: str | None = None, technical_indicators: bool = False,
) -> DailyPanel:
    last_closed = _last_closed_day()
    last = min(pd.Timestamp(end).normalize(), last_closed) if end else last_closed
    frames: dict[str, pd.DataFrame] = {}
    coverage: dict[str, dict] = {}
    errors = []
    for ticker in tickers:
        try:
            frame, source = _load_daily(ticker, root, last)
            frame = frame.loc[:last]
            if len(frame) < 730:
                raise ValueError(f"{ticker}: {len(frame)} сессий, нужно как минимум 730")
        except (ValueError, KeyError) as error:
            errors.append(str(error))
            continue
        frames[ticker] = frame
        coverage[ticker] = {
            "source": source, "sessions": len(frame),
            "start": frame.index[0].date().isoformat(),
            "end": frame.index[-1].date().isoformat(),
        }
    if errors:
        raise ValueError("Недостаточно данных для выбранного списка: " + "; ".join(errors))
    panel = pd.concat(frames, axis=1).sort_index()
    common_start = max(frame.index[0] for frame in frames.values())
    common_end = min(frame.index[-1] for frame in frames.values())
    panel = panel.loc[common_start:common_end]
    panel = panel.loc[panel.index.dayofweek < 5]
    per_day = panel.xs("close", axis=1, level=1).notna().sum(axis=1)
    # Regular weekday session schedule. A majority threshold prevents an
    # isolated bad archive row from expanding the exchange calendar.
    panel = panel.loc[per_day >= (len(tickers) + 1) // 2]
    for ticker in tickers:
        series = panel[ticker]
        coverage[ticker]["missing_sessions"] = int(series["close"].isna().sum())
        # Raw archival prices need an explicit adjustment before large mechanical jumps
        # can become returns or orders. Fail closed instead of trading a spurious split.
        gap = series["open"] / series["close"].ffill().shift(1)
        jumps = gap[(gap < 0.40) | (gap > 2.50)]
        if len(jumps):
            when = ", ".join(jumps.index.strftime("%Y-%m-%d"))
            raise ValueError(f"{ticker}: скачок цены {when}. Проверьте корпоративные действия и загрузите скорректированный ряд.")
    return build_panel(panel, coverage=coverage, technical_indicators=technical_indicators)


def build_panel(
    panel: pd.DataFrame, *, coverage: dict | None = None, technical_indicators: bool = False,
) -> DailyPanel:
    dates = pd.DatetimeIndex(panel.index)
    fields = {name: panel.xs(name, axis=1, level=1) for name in PRICE_COLUMNS}
    open_, high, low, close, volume = (fields[name] for name in PRICE_COLUMNS)
    returns = {period: close.pct_change(period, fill_method=None) for period in (1, 5, 20, 60, 120)}
    intraday = close / open_ - 1
    spread = (high - low) / close
    volatility = {period: returns[1].rolling(period, min_periods=period // 2).std() for period in (20, 60)}
    turnover = close * volume
    if technical_indicators and "turnover" in panel.columns.get_level_values(1):
        turnover = panel.xs("turnover", axis=1, level=1)
    activity = turnover if technical_indicators else volume
    liquidity = np.log1p(turnover.rolling(20, min_periods=10).median())
    breadth = returns[60].gt(0).where(returns[60].notna()).mean(axis=1)
    market_return = returns[1].median(axis=1)

    def across(series: pd.Series) -> np.ndarray:
        return np.broadcast_to(series.to_numpy()[:, None], close.shape)

    def relative(frame: pd.DataFrame) -> np.ndarray:
        return (frame.rank(axis=1, pct=True) - 0.5).to_numpy()

    features = [
        *(returns[period].to_numpy() for period in (1, 5, 20, 60, 120)),
        (open_ / close.shift(1) - 1).to_numpy(), intraday.to_numpy(), spread.to_numpy(),
        ((close - low) / (high - low).replace(0, np.nan) - 0.5).to_numpy(),
        np.log(activity / activity.rolling(20, min_periods=10).median()).to_numpy(),
        liquidity.to_numpy(), volatility[20].to_numpy(), volatility[60].to_numpy(),
        (close / high.rolling(60, min_periods=40).max() - 1).to_numpy(),
        across(returns[5].median(axis=1)), across(returns[20].median(axis=1)),
        across(market_return.rolling(20, min_periods=10).std()), across(breadth),
        relative(returns[20]), relative(returns[60]), relative(liquidity), relative(volatility[20]),
    ]
    if technical_indicators:
        features.extend(indicator.to_numpy() for indicator in calculate_indicators(high, low, close, turnover))
    x = np.stack(features, axis=2).astype(np.float32)
    y = np.stack([(open_.shift(-1 - horizon) / open_.shift(-1) - 1).to_numpy() for horizon in HORIZONS], axis=2)
    x[~np.isfinite(x)] = np.nan
    x[close.isna().to_numpy()] = np.nan
    momentum = (0.50 * relative(returns[20]) + 0.35 * relative(returns[60]) + 0.15 * relative(returns[120]))
    return DailyPanel(
        dates, open_.to_numpy(), close.to_numpy(), x, y.astype(np.float32),
        breadth.to_numpy(), momentum, coverage or {},
    )
