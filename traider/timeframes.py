"""MOEX ISS candle intervals used for training / data."""

from __future__ import annotations

# interval code → human label (ru)
TIMEFRAMES: dict[int, str] = {
    1: "1 минута",
    10: "10 минут",
    30: "30 минут",
    60: "1 час",
    24: "1 день",
    7: "1 неделя",
    31: "1 месяц",
    4: "4 часа",
}

# typical MOEX session bars per calendar day (approx) for episode scaling hints
BARS_PER_DAY: dict[int, int] = {
    1: 540,
    10: 54,
    30: 18,
    60: 9,
    4: 3,
    24: 1,
    7: 1,
    31: 1,
}


def timeframe_label(interval: int) -> str:
    return TIMEFRAMES.get(int(interval), f"{interval}")


def list_timeframes() -> list[dict]:
    order = (1, 10, 30, 60, 4, 24, 7, 31)
    return [{"interval": i, "label": TIMEFRAMES[i], "bars_per_day": BARS_PER_DAY.get(i, 1)} for i in order]
