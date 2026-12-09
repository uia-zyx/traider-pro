from __future__ import annotations

from typing import Literal

import numpy as np

from traider.broker.base import Broker, RebalanceResult

MarginMode = Literal["gross", "bcs_discount"]


class SimBroker(Broker):
    """Симулятор исполнения как у live market-ордеров.

    - решение по mark-цене бара t
    - fill на следующей цене (open/close t+1) + adverse slippage / half-spread
    - комиссия fee_rate на вход и на выход отдельно (0.03% + 0.03%)
    - лотность lot_size
    - max_bar_participation: не больше доли объёма бара за один fill
    - margin_mode=gross: cap по сумме |w| ≤ max_gross
    - margin_mode=bcs_discount: cap по sum(|w|*discount) ≤ margin_budget;
      покупки могут уходить в заём (cash < 0), как на маржинальном счёте БКС
    - apply_overnight: плата за заём cash и за шорт (годовые ставки / 365)
    - apply_dividends: начисление дивиденда лонгу / списание со шорта
    """

    def __init__(
        self,
        n_assets: int,
        *,
        fee_rate: float = 0.0003,
        slippage: float = 0.0001,
        lot_size: int = 1,
        max_bar_participation: float = 0.10,
        max_gross: float = 1.0,
        spreads: np.ndarray | None = None,
        margin_mode: MarginMode = "gross",
        discounts: np.ndarray | None = None,
        margin_budget: float = 1.0,
        overnight_borrow_rate: float = 0.0,
        overnight_short_rate: float = 0.0,
    ):
        self.n = int(n_assets)
        self.fee_rate = float(fee_rate)
        self.slippage = float(slippage)
        self.lot_size = max(1, int(lot_size))
        self.max_bar_participation = float(np.clip(max_bar_participation, 0.0, 1.0))
        self.max_gross = float(max(1.0, max_gross))
        self.margin_mode: MarginMode = margin_mode
        self.margin_budget = float(max(1e-12, margin_budget))
        # Annualized simple rates; charged per calendar day in apply_overnight.
        self.overnight_borrow_rate = float(max(0.0, overnight_borrow_rate))
        self.overnight_short_rate = float(max(0.0, overnight_short_rate))
        if discounts is None:
            self.discounts = np.ones(self.n, dtype=np.float64)
        else:
            from traider.portfolio.margin import normalize_discount

            d = np.asarray(discounts, dtype=np.float64).reshape(-1)
            if d.shape[0] != self.n:
                raise ValueError(f"discounts length {d.shape[0]} != n_assets {self.n}")
            self.discounts = np.asarray(
                [normalize_discount(float(x)) for x in d], dtype=np.float64
            )
        if spreads is None:
            self.spreads = np.full(self.n, float(slippage), dtype=np.float64)
        else:
            sp = np.asarray(spreads, dtype=np.float64).reshape(-1)
            if sp.shape[0] != self.n:
                raise ValueError(f"spreads length {sp.shape[0]} != n_assets {self.n}")
            self.spreads = np.maximum(sp, 0.0)
        self._cash = 0.0
        self._shares = np.zeros(self.n, dtype=np.float64)

    def reset(self, cash: float) -> None:
        self._cash = float(cash)
        self._shares = np.zeros(self.n, dtype=np.float64)

    @property
    def cash(self) -> float:
        return float(self._cash)

    @property
    def shares(self) -> np.ndarray:
        return self._shares.copy()

    def equity(self, prices: np.ndarray) -> float:
        p = np.asarray(prices, dtype=np.float64)
        return float(self._cash + float(np.dot(self._shares, p)))

    def weights(self, prices: np.ndarray) -> np.ndarray:
        eq = self.equity(prices)
        if eq <= 1e-8:
            return np.zeros(self.n, dtype=np.float64)
        p = np.asarray(prices, dtype=np.float64)
        return (self._shares * p) / eq

    def apply_overnight(self, prices: np.ndarray, *, days: float = 1.0) -> float:
        """Charge overnight borrow (negative cash) and short stock financing.

        Rates are annualized; ``days`` is the fraction of a 365-day year.
        Returns total cash paid (always ≥ 0).
        """
        days = float(max(0.0, days))
        if days <= 0.0:
            return 0.0
        p = np.asarray(prices, dtype=np.float64)
        if p.shape[0] != self.n:
            raise ValueError(f"prices length {p.shape[0]} != n_assets {self.n}")
        paid = 0.0
        if self._cash < 0.0 and self.overnight_borrow_rate > 0.0:
            paid += (-self._cash) * self.overnight_borrow_rate * (days / 365.0)
        if self.overnight_short_rate > 0.0:
            short_notional = float(np.sum(np.maximum(-self._shares, 0.0) * p))
            paid += short_notional * self.overnight_short_rate * (days / 365.0)
        if paid > 0.0:
            self._cash -= paid
        return float(paid)

    def apply_dividends(self, dividends_per_share: np.ndarray) -> float:
        """Credit longs / debit shorts by ``shares * dividend`` (cash settlement).

        Returns net cash change (positive if longs receive more than shorts pay).
        """
        div = np.asarray(dividends_per_share, dtype=np.float64).reshape(-1)
        if div.shape[0] != self.n:
            raise ValueError(f"dividends length {div.shape[0]} != n_assets {self.n}")
        net = float(np.dot(self._shares, div))
        self._cash += net
        return net

    def fill_price(self, mid: float, *, side: Literal["buy", "sell"], i: int) -> float:
        """Execution price after adverse slippage and half-spread."""
        half = 0.5 * float(self.spreads[i])
        slip = float(self.slippage)
        if side == "buy":
            return float(mid) * (1.0 + half + slip)
        return float(mid) * (1.0 - half - slip)

    def _cap_qty(
        self, qty: float, bar_volume: float | None
    ) -> float:
        if bar_volume is None or self.max_bar_participation <= 0.0:
            return float(qty)
        if not np.isfinite(bar_volume) or bar_volume <= 0.0:
            return 0.0
        cap = bar_volume * self.max_bar_participation
        return float(min(qty, cap))

    def _margin_used(self, prices: np.ndarray) -> float:
        from traider.portfolio.margin import margin_usage

        p = np.asarray(prices, dtype=np.float64)
        w = self.weights(p)
        return margin_usage(w, self.discounts)

    def rebalance_to_weights(
        self,
        target_weights: np.ndarray,
        fill_prices: np.ndarray,
        *,
        bar_volumes: np.ndarray | None = None,
    ) -> RebalanceResult:
        from traider.portfolio.margin import margin_usage, scale_weights_to_margin

        use_margin = self.margin_mode == "bcs_discount"
        if use_margin:
            # Implied per-name cap ≈ budget / min_discount (грубый потолок клипа)
            per_name_cap = max(
                1.0, float(self.margin_budget) / float(np.min(self.discounts))
            )
            target = np.clip(
                np.asarray(target_weights, dtype=np.float64), -per_name_cap, per_name_cap
            )
            target = scale_weights_to_margin(
                target, self.discounts, margin_budget=self.margin_budget
            )
        else:
            # Long/short; scale if gross exceeds max_gross (leverage / futures book).
            per_name_cap = max(1.0, float(self.max_gross))
            target = np.clip(
                np.asarray(target_weights, dtype=np.float64), -per_name_cap, per_name_cap
            )
            gross = float(np.abs(target).sum())
            if gross > self.max_gross > 0:
                target = target * (self.max_gross / gross)
        prices = np.asarray(fill_prices, dtype=np.float64)
        if prices.shape != (self.n,) or not np.all(np.isfinite(prices) & (prices > 0)):
            raise ValueError("fill_prices must contain one positive, finite price per asset")
        if target.shape != (self.n,) or not np.all(np.isfinite(target)):
            raise ValueError("target_weights must contain one finite weight per asset")
        vols = None
        if bar_volumes is not None:
            vols = np.asarray(bar_volumes, dtype=np.float64)
            if vols.shape[0] != self.n:
                raise ValueError("bar_volumes length mismatch")

        eq = self.equity(prices)
        target_value = target * max(eq, 0.0)
        target_shares = target_value / prices
        # лотность (сохраняем знак для шортов)
        target_shares = np.sign(target_shares) * (
            np.floor(np.abs(target_shares) / self.lot_size) * self.lot_size
        )

        delta = target_shares - self._shares
        fees = 0.0
        notional = 0.0
        n_orders = 0

        # 1) продажи / открытие шорта — освобождаем/добавляем кэш
        for i in range(self.n):
            if delta[i] >= 0:
                continue
            qty = -delta[i]
            if vols is not None:
                qty = self._cap_qty(qty, float(vols[i]))
                qty = np.floor(qty / self.lot_size) * self.lot_size
            if qty < self.lot_size * 0.5:
                delta[i] = 0.0
                continue
            px = self.fill_price(float(prices[i]), side="sell", i=i)
            trade = qty * px
            fee = trade * self.fee_rate
            self._cash += trade - fee
            self._shares[i] -= qty
            fees += fee
            notional += trade
            n_orders += 1

        # 2) покупки / закрытие шорта
        buy_idx = [i for i in range(self.n) if delta[i] > 0]
        # cover shorts first (frees margin), then open/add longs
        buy_idx.sort(key=lambda k: (0 if self._shares[k] < 0 else 1, k))
        for i in buy_idx:
            qty = float(delta[i])
            if vols is not None:
                qty = self._cap_qty(qty, float(vols[i]))
                qty = np.floor(qty / self.lot_size) * self.lot_size
            if qty < self.lot_size * 0.5:
                continue
            px = self.fill_price(float(prices[i]), side="buy", i=i)
            cost = qty * px
            fee = cost * self.fee_rate
            total = cost + fee
            if use_margin:
                # Маржинальный счёт: заём разрешён, ограничение — ГО после сделки.
                # Покрытие существующего шорта всегда снижает риск и не должно
                # блокироваться маржой (иначе шорты «залипают» и копятся).
                cover_part = float(min(qty, max(0.0, -float(self._shares[i]))))
                eq_now = self.equity(prices)
                shares_try = self._shares.copy()
                shares_try[i] += qty
                w_try = (shares_try * prices) / max(eq_now, 1e-8)
                if (
                    qty > cover_part + 1e-12
                    and margin_usage(w_try, self.discounts) > self.margin_budget + 1e-9
                ):
                    # Урезаем qty под оставшийся бюджет маржи
                    cur_w = self.weights(prices)
                    used = margin_usage(cur_w, self.discounts)
                    room = max(0.0, self.margin_budget - used)
                    d_i = float(self.discounts[i])
                    max_notional = room / max(d_i, 1e-12) * eq_now
                    afford = max_notional / max(px * (1.0 + self.fee_rate), 1e-12)
                    if vols is not None:
                        afford = self._cap_qty(afford, float(vols[i]))
                    afford = np.floor(afford / self.lot_size) * self.lot_size
                    afford = max(float(afford), cover_part)
                    if afford < self.lot_size:
                        continue
                    qty = float(afford)
                    cost = qty * px
                    fee = cost * self.fee_rate
                    total = cost + fee
                self._cash -= total
                self._shares[i] += qty
                fees += fee
                notional += cost
                n_orders += 1
            elif total <= self._cash + 1e-9:
                self._cash -= total
                self._shares[i] += qty
                fees += fee
                notional += cost
                n_orders += 1
            else:
                afford = self._cash / max(px * (1.0 + self.fee_rate), 1e-12)
                if vols is not None:
                    afford = self._cap_qty(afford, float(vols[i]))
                afford = np.floor(afford / self.lot_size) * self.lot_size
                if afford >= self.lot_size:
                    cost = afford * px
                    fee = cost * self.fee_rate
                    self._cash -= cost + fee
                    self._shares[i] += afford
                    fees += fee
                    notional += cost
                    n_orders += 1
        eq_after = self.equity(prices)
        w = self.weights(prices)
        return RebalanceResult(
            cash=self._cash,
            shares=self._shares.copy(),
            weights=w,
            equity=eq_after,
            fees_paid=float(fees),
            notional_traded=float(notional),
            n_orders=int(n_orders),
        )
