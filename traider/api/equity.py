"""Shared equity chart serialization."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import HTTPException


def equity_series(path: Path, limit: int) -> dict:
    if not path.is_file():
        raise HTTPException(status_code=404, detail="equity not found")
    frame = pd.read_parquet(path, columns=["time", "equity"])
    frame = frame.dropna().sort_values("time").drop_duplicates("time", keep="last")
    frame = frame[np.isfinite(frame["time"]) & np.isfinite(frame["equity"])]
    if len(frame) > limit:
        indices = np.linspace(0, len(frame) - 1, num=limit, dtype=int)
        frame = frame.iloc[indices]
    return {
        "time": frame["time"].astype(int).tolist(),
        "equity": frame["equity"].astype(float).tolist(),
        "n": len(frame),
    }
