"""Portfolio selection criteria for validation windows."""

from __future__ import annotations

import math
from typing import Any


def validation_score(metrics: dict[str, Any]) -> float | None:
    """Prefer net risk-adjusted returns when the validation book was active."""
    sharpe = float(metrics["sharpe"])
    drawdown = abs(float(metrics["max_dd"]))
    if (
        metrics["n_days"] < 15
        or metrics["n_trades"] < 5
        or not math.isfinite(sharpe)
        or not math.isfinite(drawdown)
        or drawdown >= 0.30
    ):
        return None
    return sharpe - 2.0 * drawdown
