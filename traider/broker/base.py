from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class RebalanceResult:
    cash: float
    shares: np.ndarray
    weights: np.ndarray
    equity: float
    fees_paid: float
    notional_traded: float
    n_orders: int


class Broker(ABC):
    """Единый контракт для SimBroker и будущего LiveBroker."""

    @abstractmethod
    def reset(self, cash: float) -> None: ...

    @abstractmethod
    def equity(self, prices: np.ndarray) -> float: ...

    @abstractmethod
    def weights(self, prices: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def rebalance_to_weights(
        self,
        target_weights: np.ndarray,
        fill_prices: np.ndarray,
        **kwargs,
    ) -> RebalanceResult: ...

    @property
    @abstractmethod
    def cash(self) -> float: ...

    @property
    @abstractmethod
    def shares(self) -> np.ndarray: ...
