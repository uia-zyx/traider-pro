"""BCS-style margin (discount / haircut) vs gross leverage.

BCS Trade API отдаёт `discountLong` по тикеру — доля стоимости позиции,
блокируемая как ГО/маржа. При discount=1 нужен 100% кэша (плеча нет);
при 0.25 теоретически до ~4× нотионала при полном использовании маржи.

Симуляция раньше масштабировала веса как gross = sum(|w|) ≤ L.
В режиме `bcs_discount` ограничение: sum(|w_i| * discount_i) ≤ margin_budget.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def normalize_discount(discount: float | None) -> float:
    """Приводит discountLong к (0, 1]. Невалидное → 1.0 (без плеча)."""
    if discount is None:
        return 1.0
    try:
        d = float(discount)
    except (TypeError, ValueError):
        return 1.0
    if not np.isfinite(d) or d <= 0:
        return 1.0
    return float(min(d, 1.0))


def implied_leverage(discount: float | None) -> float:
    """Макс. теоретическое плечо 1/discount при одном инструменте."""
    d = normalize_discount(discount)
    return float(1.0 / d)


def parse_discounts_payload(raw: Any) -> dict[str, float]:
    """Список/словарь BCS → {TICKER: discountLong}."""
    out: dict[str, float] = {}
    if raw is None:
        return out
    if isinstance(raw, dict) and not any(
        k in raw for k in ("ticker", "discountLong", "discount_long")
    ):
        # уже map или обёртка
        items = (
            raw.get("instruments")
            or raw.get("discounts")
            or raw.get("data")
            or raw.get("items")
        )
        if isinstance(items, list):
            raw = items
        else:
            for k, v in raw.items():
                if isinstance(v, (int, float)):
                    out[str(k).upper()] = normalize_discount(float(v))
                elif isinstance(v, dict):
                    d = v.get("discountLong", v.get("discount_long", v.get("discount")))
                    out[str(k).upper()] = normalize_discount(d)
            return out
    if isinstance(raw, list):
        for row in raw:
            if not isinstance(row, dict):
                continue
            t = str(row.get("ticker") or "").upper()
            if not t:
                continue
            d = row.get("discountLong", row.get("discount_long", row.get("discount")))
            out[t] = normalize_discount(d)
    return out


def discounts_array(
    tickers: list[str], discounts: dict[str, float] | None, *, default: float = 1.0
) -> np.ndarray:
    d0 = normalize_discount(default)
    disc = discounts or {}
    return np.asarray(
        [normalize_discount(disc.get(t.upper(), d0)) for t in tickers],
        dtype=np.float64,
    )


def margin_usage(weights: np.ndarray, discounts: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    d = np.asarray(discounts, dtype=np.float64)
    if w.shape != d.shape:
        raise ValueError("weights/discounts shape mismatch")
    return float(np.sum(np.abs(w) * d))


def scale_weights_to_margin(
    weights: np.ndarray,
    discounts: np.ndarray,
    *,
    margin_budget: float = 1.0,
) -> np.ndarray:
    """Масштабирует веса так, чтобы sum(|w|*d) ≤ margin_budget."""
    w = np.asarray(weights, dtype=np.float64).copy()
    d = np.asarray(discounts, dtype=np.float64)
    budget = max(1e-12, float(margin_budget))
    used = margin_usage(w, d)
    if used <= budget or used <= 1e-12:
        return w
    return w * (budget / used)


def summarize_discounts(
    discounts: dict[str, float], tickers: list[str] | None = None
) -> dict[str, Any]:
    rows = []
    src = discounts
    if tickers:
        src = {t: discounts.get(t.upper(), 1.0) for t in tickers}
    for t, d0 in sorted(src.items()):
        d = normalize_discount(d0)
        rows.append(
            {
                "ticker": t,
                "discount_long": d,
                "implied_leverage": round(implied_leverage(d), 4),
                "haircut_pct": round(d * 100.0, 2),
            }
        )
    vals = [r["discount_long"] for r in rows] or [1.0]
    return {
        "n": len(rows),
        "min_discount": float(min(vals)),
        "max_discount": float(max(vals)),
        "median_discount": float(np.median(vals)),
        "max_implied_leverage": float(implied_leverage(min(vals))),
        "instruments": rows,
        "note": (
            "discountLong=1 → маржа 100% нотионала (плеча нет). "
            "Меньше 1 → доступно плечо ≈ 1/discount."
        ),
    }
