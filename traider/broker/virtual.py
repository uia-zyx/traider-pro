from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class VirtualPortfolio:
    """Виртуальный кэш для live-симуляции без реальных заявок в БКС."""

    cash: float = 1_000_000.0
    fee_rate: float = 0.0003
    shares: dict[str, float] = field(default_factory=dict)
    # заёмный остаток по тикеру (плечо): equity = cash + mtm − debt
    debt: dict[str, float] = field(default_factory=dict)
    avg_price: dict[str, float] = field(default_factory=dict)
    orders: list[dict[str, Any]] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    initial_cash: float = 1_000_000.0

    def reset(self, cash: float) -> None:
        self.cash = float(cash)
        self.initial_cash = float(cash)
        self.shares = {}
        self.debt = {}
        self.avg_price = {}
        self.orders = []
        self.started_at = time.time()

    def total_debt(self) -> float:
        return float(sum(self.debt.values()))

    def positions(self, prices: dict[str, float] | None = None) -> list[dict[str, Any]]:
        prices = prices or {}
        eq = self.equity(prices)
        out = []
        for t, qty in sorted(self.shares.items()):
            if abs(qty) < 1e-12:
                continue
            px = float(prices.get(t) or 0.0)
            avg = float(self.avg_price.get(t) or 0.0)
            if px <= 0:
                px = avg
            val = qty * px
            out.append(
                {
                    "ticker": t,
                    "quantity": qty,
                    "avg_price": avg or None,
                    "current_price": px or None,
                    "current_value_rub": round(val, 2) if px else None,
                    "debt_rub": round(float(self.debt.get(t) or 0.0), 2),
                    "weight": round(val / eq, 4) if eq > 0 and px else None,
                    "side": "long" if qty > 0 else "short",
                    "source": "virtual",
                }
            )
        return out

    def equity(self, prices: dict[str, float] | None = None) -> float:
        prices = prices or {}
        total = float(self.cash) - self.total_debt()
        for t, qty in self.shares.items():
            px = float(prices.get(t) or 0.0)
            if px <= 0:
                # нет котировки — берём среднюю, иначе капитал «пропадает» до продажи
                px = float(self.avg_price.get(t) or 0.0)
            total += float(qty) * px
        return total

    def place(
        self,
        *,
        ticker: str,
        side: str,
        quantity: int,
        price: float,
        leverage: float = 1.0,
    ) -> dict[str, Any]:
        t = ticker.upper()
        qty = float(abs(int(quantity)))
        px = float(price)
        lev = max(1.0, float(leverage or 1.0))
        if qty <= 0 or px <= 0:
            raise ValueError("quantity и price должны быть > 0")
        notional = qty * px
        fee = notional * self.fee_rate
        side_l = side.lower()
        if side_l in ("buy", "long", "1"):
            margin = notional / lev
            loan = notional - margin
            cost = margin + fee
            if cost > self.cash + 1e-6:
                raise ValueError(
                    f"недостаточно маржи при ×{lev:g}: нужно {cost:.2f}, свободно {self.cash:.2f}"
                )
            have = self.shares.get(t, 0.0)
            avg = float(self.avg_price.get(t) or 0.0)
            ns = have + qty
            self.avg_price[t] = (
                (have * avg + notional) / ns if ns > 1e-12 and have >= 0 else px
            )
            self.shares[t] = ns
            self.debt[t] = float(self.debt.get(t) or 0.0) + loan
            self.cash -= cost
            side_out = "buy"
        else:
            have = self.shares.get(t, 0.0)
            if qty > have + 1e-9:
                raise ValueError(f"недостаточно акций {t}: есть {have}, нужно {qty}")
            frac = qty / have if have > 1e-12 else 1.0
            loan_release = float(self.debt.get(t) or 0.0) * frac
            self.shares[t] = have - qty
            if abs(self.shares[t]) < 1e-12:
                self.shares.pop(t, None)
                self.avg_price.pop(t, None)
                self.debt.pop(t, None)
            else:
                self.debt[t] = max(0.0, float(self.debt.get(t) or 0.0) - loan_release)
            # Выручка минус погашение займа (иначе equity растёт на loan только после продажи)
            self.cash += notional - fee - loan_release
            side_out = "sell"
        entry = {
            "ticker": t,
            "side": side_out,
            "quantity": int(qty),
            "price": px,
            "fee": round(fee, 4),
            "leverage": lev,
            "margin": round(notional / lev, 2) if side_out == "buy" else None,
            "order_type": "market",
            "source": "virtual",
            "cash_after": round(self.cash, 2),
            "debt_after": round(self.total_debt(), 2),
            "ts": time.time(),
        }
        self.orders.insert(0, entry)
        self.orders = self.orders[:100]
        return entry

    def summary(self, prices: dict[str, float] | None = None) -> dict[str, Any]:
        prices = prices or {}
        eq = self.equity(prices)
        ret = eq / self.initial_cash - 1.0 if self.initial_cash else 0.0
        pos = self.positions(prices)
        sec = sum(float(p.get("current_value_rub") or p.get("value") or 0) for p in pos)
        debt = self.total_debt()
        return {
            "cash": round(self.cash, 2),
            "cash_rub": round(self.cash, 2),
            "cash_free_rub": round(self.cash, 2),
            "cash_locked_rub": round(debt, 2),
            "debt_rub": round(debt, 2),
            "cash_balances": [
                {
                    "currency": "RUB",
                    "ticker": "RUB",
                    "quantity": round(self.cash, 2),
                    "locked": round(debt, 2),
                    "free": round(self.cash, 2),
                    "value_rub": round(self.cash, 2),
                    "display_name": "RUB",
                    "source": "virtual",
                }
            ],
            "securities_value_rub": round(sec, 2),
            "equity_rub": round(eq, 2),
            "equity": round(eq, 2),
            "unrealized_pl": round(eq - self.initial_cash, 2),
            "initial_cash": self.initial_cash,
            "ret": round(ret, 6),
            "positions_count": len([q for q in self.shares.values() if abs(q) > 0]),
            "positions": pos,
            # Свободный кэш (плечо применяется при заявке, не раздувает BP здесь)
            "buying_power": round(self.cash, 2),
        }
