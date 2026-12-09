"""Feature registry v4 — relative / causal indicators, no hand styles."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_VERSION = "v4_rel_cs_causal"

FEATURE_COLS = (
    "ret_1",
    "ret_5",
    "ret_20",
    "ret_54",
    "hl_range_pct",
    "body_signed",
    "vol_ratio_20",
    "atr_n",
    "atr_expand",
    "adx_n",
    "rsi_n",
    "macd_n",
    "bb_squeeze",
    "ema50_dist",
    "ema200_dist",
    "vwap_dist",
    "donch_pos",
    "obv_z",
    "stoch_k_n",
    "hour_sin",
    "hour_cos",
)


def _ewm(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def session_bars_for_index(index: pd.DatetimeIndex, *, session_minutes: int = 540) -> int:
    """Bars per trading session inferred from median bar spacing.

    Default session_minutes=540 ≈ 9 hours (MOEX main session). Returns at least 1.
    For 10m bars → 54; for 30m → 18; for 60m → 9.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(index)).sort_values()
    if len(idx) < 3:
        return max(1, int(session_minutes // 10))
    seconds = idx.to_series().diff().dt.total_seconds().to_numpy(dtype=np.float64)
    minutes = seconds[np.isfinite(seconds) & (seconds > 0)] / 60.0
    if minutes.size == 0:
        return max(1, int(session_minutes // 10))
    bar_min = float(np.median(minutes))
    bar_min = max(bar_min, 1.0)
    return max(1, int(round(float(session_minutes) / bar_min)))


def build_features_v4(
    ohlcv: pd.DataFrame, *, bar_minutes: int | None = None
) -> pd.DataFrame:
    """Build relative features from OHLCV with DatetimeIndex or begin column."""
    df = ohlcv.copy()
    if "begin" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        df = df.set_index(pd.to_datetime(df["begin"]))
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    df = df.loc[df.index.notna() & ~df.index.duplicated(keep="last")].sort_index()
    price_columns = [column for column in ("open", "high", "low", "close") if column in df]
    prices = df[price_columns].apply(pd.to_numeric, errors="coerce")
    df = df.loc[(np.isfinite(prices) & prices.gt(0)).all(axis=1)]

    close = df["close"].astype(float)
    high = df["high"].astype(float) if "high" in df.columns else close
    low = df["low"].astype(float) if "low" in df.columns else close
    open_ = df["open"].astype(float) if "open" in df.columns else close
    if "volume" in df.columns:
        volume = pd.to_numeric(df["volume"], errors="coerce").astype(float)
        volume = volume.where(np.isfinite(volume) & volume.ge(0.0), 0.0)
    else:
        volume = pd.Series(0.0, index=df.index)
    vol = volume.clip(lower=1.0)

    hl = (high - low).clip(lower=1e-8)
    prev = close.shift(1).fillna(close)
    tr = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().clip(lower=1e-8)
    atr_sma = atr.rolling(20, min_periods=1).mean().clip(lower=1e-8)

    sma20 = close.rolling(20, min_periods=1).mean()
    std20 = close.rolling(20, min_periods=1).std().fillna(0.0)
    bb_w = ((4.0 * std20) / sma20.replace(0, 1e-8)).clip(0, 5)
    bb_w_ma = bb_w.rolling(50, min_periods=5).mean().replace(0, 1e-8)

    vol_ma = vol.rolling(20, min_periods=1).mean().clip(lower=1.0)
    delta = close.diff().fillna(0.0)
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - (100 / (1 + gain / loss.replace(0, 1e-8)))

    up = high.diff().fillna(0)
    down = (-low.diff()).fillna(0)
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1e-8)).fillna(0)
    adx = dx.ewm(alpha=1 / 14, adjust=False).mean()

    ema12, ema26 = _ewm(close, 12), _ewm(close, 26)
    macd = ema12 - ema26
    macd_sig = _ewm(macd, 9)
    macd_hist = macd - macd_sig

    ema50, ema200 = _ewm(close, 50), _ewm(close, 200)
    donch_h = high.shift(1).rolling(20, min_periods=1).max()
    donch_l = low.shift(1).rolling(20, min_periods=1).min()
    donch_span = (donch_h - donch_l).replace(0, 1e-8)

    direction = np.sign(close.diff().fillna(0))
    obv = (direction * vol).cumsum()
    obv_z = ((obv - obv.rolling(20, min_periods=1).mean()) / obv.rolling(20, min_periods=1).std().replace(0, 1e-8)).clip(-5, 5)

    if bar_minutes is not None and bar_minutes <= 0:
        raise ValueError("bar_minutes must be positive")
    session = (
        max(1, round(540 / bar_minutes))
        if bar_minutes is not None
        else session_bars_for_index(df.index)
    )
    vwap = (close * vol).rolling(session, min_periods=1).sum() / vol.rolling(session, min_periods=1).sum().clip(lower=1)

    low14 = low.rolling(14, min_periods=1).min()
    high14 = high.rolling(14, min_periods=1).max()
    stoch = (100 * (close - low14) / (high14 - low14).replace(0, 1e-8)).rolling(3, min_periods=1).mean()

    hour = df.index.hour + df.index.minute / 60.0
    out = pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "atr": atr,
            "ret_1": close.pct_change(1).fillna(0),
            "ret_5": close.pct_change(5).fillna(0),
            "ret_20": close.pct_change(20).fillna(0),
            "ret_54": close.pct_change(54).fillna(0),
            "hl_range_pct": (hl / close).clip(0, 0.2),
            "body_signed": ((close - open_) / hl).clip(-1, 1),
            "vol_ratio_20": (vol / vol_ma).clip(0, 15),
            "atr_n": (atr / close).clip(0, 0.2),
            "atr_expand": (atr / atr_sma).clip(0, 5),
            "adx_n": (adx / 100).clip(0, 1),
            "rsi_n": ((rsi - 50) / 50).clip(-1, 1),
            "macd_n": (macd_hist / close).clip(-0.05, 0.05),
            "bb_squeeze": (bb_w / bb_w_ma).clip(0, 3),
            "ema50_dist": (close / ema50.replace(0, 1e-8) - 1).clip(-0.2, 0.2),
            "ema200_dist": (close / ema200.replace(0, 1e-8) - 1).clip(-0.3, 0.3),
            "vwap_dist": (close / vwap.replace(0, 1e-8) - 1).clip(-0.15, 0.15),
            "donch_pos": ((close - donch_l) / donch_span).clip(0, 1),
            "obv_z": obv_z.fillna(0),
            "stoch_k_n": ((stoch - 50) / 50).clip(-1, 1),
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
        },
        index=df.index,
    )
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def add_cross_sectional_ranks(
    panel: pd.DataFrame,
    cols: tuple[str, ...] = ("ret_5", "ret_20", "vol_ratio_20", "atr_n"),
) -> pd.DataFrame:
    """Add cross-sectional ranks within each timestamp across tickers."""
    if "ticker" not in panel.columns or not isinstance(panel.index, pd.DatetimeIndex):
        return panel
    out = panel.copy()
    for c in cols:
        if c not in out.columns:
            continue
        out[f"cs_rank_{c}"] = out.groupby(out.index)[c].rank(pct=True)
    return out
