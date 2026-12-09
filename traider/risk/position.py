"""ATR-based position manager: stop, breakeven, scale-out, trail, vol sizing."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PositionState:
    ticker: str
    qty: float = 0.0
    entry: float = 0.0
    stop: float = 0.0
    trail: float = 0.0
    peak: float = 0.0
    scaled: bool = False
    bars_held: int = 0


@dataclass
class PositionManager:
    atr_stop_mult: float = 2.0
    breakeven_R: float = 1.0
    scale_out_R: float = 1.5
    scale_out_frac: float = 0.4
    trail_atr_mult: float = 2.5
    max_w_per_name: float = 0.25
    target_vol: float = 0.02  # daily-ish target risk contribution
    kill_dd: float = 0.25
    positions: dict[str, PositionState] = field(default_factory=dict)
    equity_peak: float = 0.0
    halted: bool = False

    def reset(self) -> None:
        self.positions.clear()
        self.equity_peak = 0.0
        self.halted = False

    def size_weight(self, atr_pct: float, alpha_proba: float, regime_frac: float) -> float:
        """Vol-targeted weight capped by max_w and regime."""
        atr_pct = max(float(atr_pct), 1e-4)
        raw = self.target_vol / atr_pct
        conf = float(np.clip((alpha_proba - 0.5) * 2.0, 0.0, 1.0))
        w = raw * conf * float(regime_frac)
        return float(np.clip(w, 0.0, self.max_w_per_name))

    def on_equity(self, equity: float) -> None:
        if equity > self.equity_peak:
            self.equity_peak = equity
        if self.equity_peak > 0 and equity / self.equity_peak - 1.0 <= -self.kill_dd:
            self.halted = True

    def open_or_update(
        self,
        ticker: str,
        price: float,
        atr: float,
        qty: float,
    ) -> PositionState:
        st = self.positions.get(ticker)
        if st is None or st.qty <= 0:
            stop = price - self.atr_stop_mult * atr
            st = PositionState(
                ticker=ticker,
                qty=qty,
                entry=price,
                stop=stop,
                trail=stop,
                peak=price,
            )
            self.positions[ticker] = st
            return st
        st.qty = qty
        st.bars_held += 1
        return st

    def update_stops(self, ticker: str, price: float, atr: float) -> float | None:
        """Return remaining qty after stops/scale (None = unchanged)."""
        st = self.positions.get(ticker)
        if st is None or st.qty <= 0:
            return 0.0
        st.bars_held += 1
        st.peak = max(st.peak, price)
        R = max(st.entry - st.stop, 1e-8)  # initial risk distance
        # Breakeven
        if price >= st.entry + self.breakeven_R * R:
            st.stop = max(st.stop, st.entry)
        # Scale-out
        if (not st.scaled) and price >= st.entry + self.scale_out_R * R:
            st.qty *= 1.0 - self.scale_out_frac
            st.scaled = True
        # Trail
        trail = price - self.trail_atr_mult * atr
        st.trail = max(st.trail, trail)
        hard = max(st.stop, st.trail)
        if price <= hard:
            st.qty = 0.0
            return 0.0
        return st.qty

    def target_weights_from_alpha(
        self,
        tickers: list[str],
        proba: np.ndarray,
        atr_pct: np.ndarray,
        regime_frac: float,
        *,
        enter_th: float = 0.55,
    ) -> np.ndarray:
        if self.halted:
            return np.zeros(len(tickers), dtype=np.float64)
        w = np.zeros(len(tickers), dtype=np.float64)
        for i, t in enumerate(tickers):
            p = float(proba[i])
            if p < enter_th:
                continue
            w[i] = self.size_weight(float(atr_pct[i]), p, regime_frac)
        s = float(w.sum())
        if s > regime_frac > 0:
            w *= regime_frac / s
        return w
