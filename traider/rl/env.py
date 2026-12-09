"""Gymnasium single-asset trading environment with SimBroker execution."""
from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from traider.broker.sim import SimBroker

# Discrete policy maps to signed exposure multipliers (fraction of leverage).
ACTION_TO_EXPOSURE = (-1.0, -0.5, 0.0, 0.5, 1.0)
N_ACTIONS = len(ACTION_TO_EXPOSURE)
FLAT_ACTION = ACTION_TO_EXPOSURE.index(0.0)


class SingleStockTradingEnv(gym.Env):
    """One ticker, discrete exposure levels, next-open fills via SimBroker.

    Observation = causal features + position one-hot + cash fraction
    + bars-in-position + unrealized PnL fraction.
    Reward = log equity return (fees already inside equity) minus optional
    turnover penalty on traded notional.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        features: np.ndarray,
        open_px: np.ndarray,
        close_px: np.ndarray,
        volume: np.ndarray,
        *,
        leverage: float = 1.0,
        fee_rate: float = 0.0003,
        slippage: float = 0.0001,
        cost_penalty: float = 0.0,
        initial_cash: float = 1_000_000.0,
        episode_length: int | None = 512,
        randomize_start: bool = True,
        weight_deadband: float = 0.05,
        max_bar_participation: float = 0.10,
        overnight_borrow_rate: float = 0.0,
        overnight_short_rate: float = 0.0,
        bar_times: np.ndarray | None = None,
        day_ids: np.ndarray | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.features = np.asarray(features, dtype=np.float32)
        self.open_px = np.asarray(open_px, dtype=np.float64)
        self.close_px = np.asarray(close_px, dtype=np.float64)
        self.volume = np.asarray(volume, dtype=np.float64)
        n = self.features.shape[0]
        if not (n == len(self.open_px) == len(self.close_px) == len(self.volume)):
            raise ValueError("feature/price length mismatch")
        if n < 10:
            raise ValueError("need at least 10 bars")

        self.n_bars = n
        self.leverage = float(max(1.0, leverage))
        self.cost_penalty = float(cost_penalty)
        self.initial_cash = float(initial_cash)
        self.episode_length = episode_length
        self.randomize_start = bool(randomize_start)
        self.weight_deadband = float(max(0.0, weight_deadband))
        if day_ids is None and bar_times is not None:
            day_ids = np.asarray(bar_times, dtype=np.int64) // 86_400
        self.day_ids = None if day_ids is None else np.asarray(day_ids, dtype=np.int64)
        if self.day_ids is not None and self.day_ids.shape != (n,):
            raise ValueError("day_ids length mismatch")

        self.feat_dim = int(self.features.shape[1])
        # features + one-hot(pos) + cash_frac + bars_in_pos + unrealized
        self.observation_space = spaces.Box(
            low=-10.0,
            high=10.0,
            shape=(self.feat_dim + N_ACTIONS + 3,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(N_ACTIONS)

        # Symmetric long/short leverage via BCS-style margin discounts.
        discount = float(1.0 / self.leverage)
        self.broker = SimBroker(
            1,
            fee_rate=fee_rate,
            slippage=slippage,
            lot_size=1,
            max_bar_participation=float(max_bar_participation),
            max_gross=self.leverage,
            margin_mode="bcs_discount",
            discounts=np.array([discount], dtype=np.float64),
            margin_budget=1.0,
            overnight_borrow_rate=float(overnight_borrow_rate),
            overnight_short_rate=float(overnight_short_rate),
        )
        self._rng = np.random.default_rng(seed)
        self._t = 0
        self._end = n - 1
        self._pos = FLAT_ACTION
        self._equity_prev = self.initial_cash
        self._entry_equity = self.initial_cash
        self._bars_in_pos = 0
        self._last_target = 0.0
        self._day_id: int | None = None

    def _mark(self) -> np.ndarray:
        return self.close_px[self._t : self._t + 1]

    def _target_weight(self, action: int) -> float:
        return float(ACTION_TO_EXPOSURE[action] * self.leverage)

    def _observation(self) -> np.ndarray:
        pos = np.zeros(N_ACTIONS, dtype=np.float32)
        pos[self._pos] = 1.0
        equity = max(self.broker.equity(self._mark()), 1e-8)
        cash_frac = float(np.clip(self.broker.cash / equity, -self.leverage, self.leverage))
        bars_norm = float(np.clip(self._bars_in_pos / 64.0, 0.0, 1.0))
        unreal = float(
            np.clip(equity / max(self._entry_equity, 1e-8) - 1.0, -2.0, 2.0)
        )
        return np.concatenate(
            [
                self.features[self._t],
                pos,
                np.array([cash_frac, bars_norm, unreal], dtype=np.float32),
            ]
        ).astype(np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        options = options or {}
        max_start = max(0, self.n_bars - 2)
        if self.episode_length is not None:
            max_start = max(0, self.n_bars - int(self.episode_length) - 1)

        if "start" in options:
            start = int(options["start"])
        elif self.randomize_start:
            start = int(self._rng.integers(0, max(1, max_start + 1)))
        else:
            start = 0

        self._t = int(np.clip(start, 0, max_start))
        if self.episode_length is None:
            self._end = self.n_bars - 1
        else:
            self._end = min(self.n_bars - 1, self._t + int(self.episode_length))

        self.broker.reset(self.initial_cash)
        self._pos = FLAT_ACTION
        self._equity_prev = self.initial_cash
        self._entry_equity = self.initial_cash
        self._bars_in_pos = 0
        self._last_target = 0.0
        self._day_id = self._unix_day(self._t)
        return self._observation(), {"t": self._t, "equity": self._equity_prev}

    def _unix_day(self, t: int) -> int | None:
        return None if self.day_ids is None else int(self.day_ids[t])

    def step(
        self, action: int
    ) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict[str, Any]]:
        action = int(action)
        if action < 0 or action >= N_ACTIONS:
            raise ValueError(f"invalid action {action}")

        target_w = self._target_weight(action)
        fill_t = self._t + 1
        fill_px = self.open_px[fill_t : fill_t + 1]
        # Only the signal bar's completed volume is known at the next open.
        bar_vol = self.volume[self._t : self._t + 1]

        day_id = self._unix_day(fill_t)
        overnight_paid = 0.0
        if day_id is not None and self._day_id is not None and day_id > self._day_id:
            overnight_paid = float(
                self.broker.apply_overnight(self._mark(), days=float(day_id - self._day_id))
            )
        self._day_id = day_id

        # Rebalance only on action change (or large drift vs last target).
        # Scaling deadband with leverage avoids continuous re-leveraging churn.
        current_w = float(self.broker.weights(fill_px)[0])
        drift_tol = max(self.weight_deadband, 0.03 * self.leverage)
        should_trade = action != self._pos or abs(current_w - self._last_target) > drift_tol
        equity_at_open = self.broker.equity(fill_px)
        if should_trade and equity_at_open > 0.0:
            result = self.broker.rebalance_to_weights(
                np.array([target_w], dtype=np.float64),
                fill_px,
                bar_volumes=bar_vol,
            )
            fees = float(result.fees_paid)
            notional = float(result.notional_traded)
            n_orders = int(result.n_orders)
            self._last_target = target_w
        else:
            fees = 0.0
            notional = 0.0
            n_orders = 0

        self._t = fill_t
        equity = max(0.0, float(self.broker.equity(self._mark()))) if equity_at_open > 0.0 else 0.0
        log_ret = float(np.log(max(equity, 1e-12) / max(self._equity_prev, 1e-12)))
        turnover = notional / max(self._equity_prev, 1e-8)
        # cost_penalty is a small extra on top of broker fees already in equity.
        reward = log_ret - self.cost_penalty * turnover

        if action != self._pos:
            self._entry_equity = equity
            self._bars_in_pos = 0
        else:
            self._bars_in_pos += 1

        # No growing hold-drag: an uncapped linear penalty dominated log-equity reward
        # and taught agents to flip exposure instead of following trends. Stuck
        # one-shot holds are rejected at portfolio selection (min trade count).

        self._equity_prev = equity
        self._pos = action

        terminated = equity <= 0.0
        truncated = not terminated and self._t >= self._end
        obs = self._observation()
        info = {
            "t": self._t,
            "equity": equity,
            "fees": fees,
            "n_orders": n_orders,
            "notional": notional,
            "overnight_paid": overnight_paid,
            "position": target_w,
            "weight": float(self.broker.weights(self._mark())[0]),
        }
        return obs, reward, terminated, truncated, info
