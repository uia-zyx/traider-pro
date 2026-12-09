"""Resample OHLCV bars to MOEX-style intervals."""

from __future__ import annotations

import pandas as pd

# MOEX interval code → pandas offset (from 10m base where possible)
_RULE: dict[int, str] = {
    10: "10min",
    30: "30min",  # from 10m base (not native MOEX ISS)
    60: "1h",
    4: "4h",
    24: "1D",
    7: "1W",
    31: "MS",
}


def resample_ohlcv(df: pd.DataFrame, interval: int) -> pd.DataFrame:
    """Resample OHLCV with begin/open/high/low/close/volume to target interval."""
    interval = int(interval)
    if interval == 10 or interval not in _RULE and interval != 1:
        if interval == 10:
            return df.copy()
    if interval == 1:
        # cannot upsample; caller should fetch native 1m
        return df.copy()

    rule = _RULE.get(interval)
    if rule is None:
        return df.copy()

    work = df.copy()
    work["begin"] = pd.to_datetime(work["begin"])
    work = work.set_index("begin").sort_index()
    agg = work.resample(rule, label="left", closed="left").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    )
    agg = agg.dropna(subset=["open", "high", "low", "close"])
    agg = agg.reset_index()
    return agg
