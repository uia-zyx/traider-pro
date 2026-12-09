"""Build liquid MOEX universe from local backup parquet."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


_TICKER_CATEGORY: dict[str, str] = {
    "SBER": "1_bluechip",
    "LKOH": "1_bluechip",
    "GAZP": "1_bluechip",
    "GMKN": "1_bluechip",
    "NVTK": "1_bluechip",
    "ROSN": "1_bluechip",
    "TATN": "1_bluechip",
    "NLMK": "3_cyclical",
    "MAGN": "3_cyclical",
    "ALRS": "3_cyclical",
    "MTLR": "4_speculative",
    "AFLT": "2_growth",
    "YDEX": "2_growth",
    "T": "2_growth",
}


def screen_liquid(
    data_dir: str | Path,
    *,
    max_names: int = 40,
    min_median_volume: float = 30_000.0,
    min_bars: int = 5_000,
) -> list[dict[str, Any]]:
    root = Path(data_dir) / "moex_universe_backup"
    if not root.exists():
        root = Path(data_dir)
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("**/*.parquet")):
        ticker = path.stem.upper().replace("_10", "").replace("_60", "")
        if len(ticker) > 12:
            continue
        try:
            df = pd.read_parquet(path, columns=["volume"] if False else None)
        except Exception:
            continue
        if len(df) < max(500, min(min_bars // 10, 2000)):
            continue
        if "volume" not in df.columns:
            continue
        med = float(df["volume"].median())
        if med < min_median_volume:
            continue
        rows.append(
            {
                "ticker": ticker,
                "median_volume": med,
                "bars": int(len(df)),
                "category": _TICKER_CATEGORY.get(ticker, "unknown"),
            }
        )
    rows.sort(key=lambda r: r["median_volume"], reverse=True)
    return rows[: max(1, int(max_names))]


def build_and_save_universe(
    data_dir: str | Path,
    out_json: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    rows = screen_liquid(data_dir, **kwargs)
    tickers = [str(r["ticker"]).upper() for r in rows]
    payload = {
        "tickers": tickers,
        "n": len(tickers),
        "screen": rows,
    }
    path = Path(out_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload
