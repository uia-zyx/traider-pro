"""Architecture from «что изучить.txt» + anti-flat / anti-churn knobs."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


def next_open_pnl(position, target, close, next_open, next_close, *, cost, slot_weight, borrow=0.0):
    """Mark old positions at the next open before applying the new positions."""
    old_gross = (position.abs().sum(dim=-1, keepdim=True) * slot_weight).clamp(min=1.0)
    new_gross = (target.abs().sum(dim=-1, keepdim=True) * slot_weight).clamp(min=1.0)
    old_weights = position * (slot_weight / old_gross)
    new_weights = target * (slot_weight / new_gross)
    gap = (old_weights * (next_open / close - 1.0)).sum(dim=-1)
    gap -= old_weights.clamp(max=0.0).abs().sum(dim=-1) * borrow
    intrabar = new_weights * (next_close / next_open - 1.0)
    turnover = torch.abs(new_weights - old_weights)
    net = (intrabar - turnover * cost).sum(dim=-1)
    return (1.0 + gap).clamp(min=0.0) * (1.0 + net).clamp(min=0.0) - 1.0


class MultiAssetTradingNet(nn.Module):
    def __init__(
        self,
        num_assets: int = 5,
        mkt_features: int = 8,
        port_features: int = 4,
        window_size: int = 16,
        conv_dim: int = 64,
        gru_hidden: int = 128,
        d_model: int = 128,
        n_heads: int = 4,
    ):
        super().__init__()
        self.num_assets = num_assets
        self.gru_hidden = gru_hidden
        self.window_size = window_size
        if window_size - 4 < 1:
            raise ValueError("window_size must be >= 5")

        self.conv_encoder = nn.Sequential(
            nn.Conv1d(mkt_features, conv_dim, kernel_size=3, padding=0),
            nn.LayerNorm([conv_dim, window_size - 2]),
            nn.SiLU(),
            nn.Conv1d(conv_dim, conv_dim, kernel_size=3, padding=0),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.gru = nn.GRU(conv_dim, gru_hidden, num_layers=1, batch_first=True)
        self.state_fusion = nn.Sequential(
            nn.Linear(gru_hidden + port_features, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cross_stock_attn = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.actor_head = nn.Sequential(nn.Linear(d_model, 64), nn.SiLU(), nn.Linear(64, 3))
        self.critic_head = nn.Sequential(nn.Linear(d_model * 2, 128), nn.SiLU(), nn.Linear(128, 1))
        nn.init.constant_(self.actor_head[-1].bias, 0.0)
        with torch.no_grad():
            self.actor_head[-1].bias[1] = -0.2

    def forward(self, mkt_win, port_state, hidden=None):
        B, T, N, W, F_mkt = mkt_win.shape
        x = mkt_win.reshape(B * T * N, W, F_mkt).permute(0, 2, 1)
        x = self.conv_encoder(x).squeeze(-1)
        x = x.view(B, T, N, -1).permute(0, 2, 1, 3).reshape(B * N, T, -1)
        if hidden is None:
            hidden = torch.zeros(1, B * N, self.gru_hidden, device=x.device, dtype=x.dtype)
        gru_out, new_hidden = self.gru(x, hidden)
        gru_out = gru_out.view(B, N, T, -1).permute(0, 2, 1, 3)
        fused = torch.cat([gru_out, port_state], dim=-1)
        emb = self.state_fusion(fused)
        emb_flat = emb.reshape(B * T, N, -1)
        cross_out = self.cross_stock_attn(emb_flat).view(B, T, N, -1)
        logits = self.actor_head(cross_out)
        mean_pool = cross_out.mean(dim=2)
        max_pool = cross_out.max(dim=2).values
        value = self.critic_head(torch.cat([mean_pool, max_pool], dim=-1))
        return logits, value, new_hidden

    @torch.no_grad()
    def act_live(
        self,
        mkt_win,
        port_state,
        hidden,
        max_positions=3,
        deterministic=True,
        conf_thresh: float = 0.08,
    ):
        logits, value, new_hidden = self.forward(mkt_win, port_state, hidden)
        probs = F.softmax(logits.squeeze(1), dim=-1)
        if deterministic:
            actions = probs.argmax(dim=-1)
        else:
            actions = Categorical(probs=probs).sample()
        p_short, p_flat, p_long = probs[:, :, 0], probs[:, :, 1], probs[:, :, 2]
        edge = torch.maximum(p_short, p_long) - p_flat
        prefer = torch.where(p_long >= p_short, torch.full_like(actions, 2), torch.zeros_like(actions))
        actions = torch.where((actions == 1) & (edge > conf_thresh), prefer, actions)
        # Drop weak directional calls back to flat
        actions = torch.where(
            (actions != 1) & (edge < conf_thresh),
            torch.ones_like(actions),
            actions,
        )
        is_active = actions != 1
        masked = torch.where(is_active, edge, torch.full_like(edge, -1.0))
        k = min(int(max_positions), int(actions.shape[-1]))
        _, topk_idx = torch.topk(masked, k=k, dim=-1)
        topk_mask = torch.zeros_like(is_active)
        topk_mask.scatter_(1, topk_idx, True)
        keep = is_active & topk_mask & (edge >= conf_thresh)
        filtered = torch.where(keep, actions, torch.ones_like(actions))
        return filtered, value.squeeze(1), new_hidden


class VectorizedMoexEnv:
    def __init__(
        self,
        features: torch.Tensor,
        prices: torch.Tensor,
        num_envs: int = 32,
        window_size: int = 16,
        ep_len: int = 120,
        fee_rate: float = 0.0004,
        slippage: float = 0.0008,
        max_slots: int = 3,
        idle_penalty: float = 0.012,
        turnover_penalty: float = 0.0003,
        fee_scale: float = 1.0,
        dd_penalty_coef: float = 0.02,
        equity_dd_coef: float = 0.0,
        equity_dd_free: float = 0.08,
        hold_bonus_coef: float = 0.15,
        loss_cut_atr: float = 0.012,
        vol_penalty_coef: float = 0.0,
        *,
        open_prices: torch.Tensor | None = None,
        borrow_fractions: torch.Tensor | None = None,
    ):
        self.features = features
        self.prices = prices
        self.open_prices = open_prices
        self.borrow_fractions = borrow_fractions
        self.total_steps, self.num_assets, self.num_mkt_feat = features.shape
        self.device = features.device
        self.num_envs = num_envs
        self.window_size = window_size
        self.ep_len = ep_len
        self.fee_rate = float(fee_rate)
        self.slippage = float(slippage)
        self.total_cost = self.fee_rate + self.slippage
        self.max_slots = max(1, int(max_slots))
        self.idle_penalty = float(idle_penalty)
        self.turnover_penalty = float(turnover_penalty)
        self.fee_scale = float(fee_scale)
        self.dd_penalty_coef = float(dd_penalty_coef)
        self.equity_dd_coef = float(equity_dd_coef)
        self.equity_dd_free = float(equity_dd_free)
        self.hold_bonus_coef = float(hold_bonus_coef)
        self.loss_cut_atr = float(loss_cut_atr)
        self.vol_penalty_coef = float(vol_penalty_coef)
        self.reset()

    def set_fee_scale(self, scale: float) -> None:
        self.fee_scale = float(max(0.1, min(1.0, scale)))

    def configure_penalties(
        self,
        *,
        idle_penalty: float | None = None,
        turnover_penalty: float | None = None,
        dd_penalty_coef: float | None = None,
        equity_dd_coef: float | None = None,
        hold_bonus_coef: float | None = None,
        vol_penalty_coef: float | None = None,
        equity_dd_free: float | None = None,
        loss_cut_atr: float | None = None,
    ) -> None:
        if idle_penalty is not None:
            self.idle_penalty = float(idle_penalty)
        if turnover_penalty is not None:
            self.turnover_penalty = float(turnover_penalty)
        if dd_penalty_coef is not None:
            self.dd_penalty_coef = float(dd_penalty_coef)
        if equity_dd_coef is not None:
            self.equity_dd_coef = float(equity_dd_coef)
        if hold_bonus_coef is not None:
            self.hold_bonus_coef = float(hold_bonus_coef)
        if vol_penalty_coef is not None:
            self.vol_penalty_coef = float(vol_penalty_coef)
        if equity_dd_free is not None:
            self.equity_dd_free = float(equity_dd_free)
        if loss_cut_atr is not None:
            self.loss_cut_atr = float(loss_cut_atr)

    def reset(self):
        max_start = self.total_steps - self.ep_len - 2
        self.t = torch.randint(
            self.window_size, max_start, (self.num_envs,), device=self.device
        )
        self.step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.pos = torch.zeros((self.num_envs, self.num_assets), device=self.device)
        self.entry_price = torch.zeros((self.num_envs, self.num_assets), device=self.device)
        self.time_in_pos = torch.zeros((self.num_envs, self.num_assets), device=self.device)
        self.max_pnl = torch.zeros((self.num_envs, self.num_assets), device=self.device)
        self.equity = torch.ones(self.num_envs, device=self.device)
        self.peak_eq = torch.ones(self.num_envs, device=self.device)
        return self._get_obs()

    def _get_obs(self):
        offsets = torch.arange(-self.window_size + 1, 1, device=self.device)
        idx = self.t.unsqueeze(1) + offsets.unsqueeze(0)
        mkt_win = self.features[idx].permute(0, 2, 1, 3).unsqueeze(1)
        curr_p = self.prices[self.t]
        unrealized = torch.where(
            self.pos != 0,
            self.pos * (curr_p - self.entry_price) / (self.entry_price + 1e-8),
            torch.zeros_like(curr_p),
        )
        port_state = torch.stack(
            [
                self.pos,
                unrealized * 100.0,
                torch.clamp(self.time_in_pos / 30.0, 0, 3),
                self.max_pnl * 100.0,
            ],
            dim=-1,
        ).unsqueeze(1)
        return mkt_win, port_state

    def step(self, actions):
        return self.step_held(actions, 1)

    def step_held(self, actions, bars: int):
        """Hold one decision across bars and return the next decision observation."""
        if bars < 1 or self.ep_len % bars:
            raise ValueError("the holding interval must divide the episode length")
        reward, done = self._advance_bar(actions)
        if bars > 1:
            for _ in range(1, bars):
                next_reward, next_done = self._advance_bar(actions)
                reward = reward + torch.where(done, 0.0, next_reward)
                done = done | next_done
            reward = (reward / bars ** 0.5).clamp(-8.0, 8.0)
        self._reset_done(done)
        return self._get_obs(), reward, done

    def _advance_bar(self, actions):
        target_pos = actions.float() - 1.0
        curr_p = self.prices[self.t]
        next_p = self.prices[self.t + 1]
        next_open = curr_p if self.open_prices is None else self.open_prices[self.t + 1]
        borrow = 0.0 if self.borrow_fractions is None else self.borrow_fractions[self.t + 1]
        step_ret = (next_p - curr_p) / (curr_p + 1e-8)
        turnover = torch.abs(target_pos - self.pos)
        slot_weight = 1.0 / self.max_slots
        pnl_sum = next_open_pnl(
            self.pos, target_pos, curr_p, next_open, next_p,
            cost=self.total_cost * self.fee_scale, slot_weight=slot_weight, borrow=borrow,
        )
        active_count = (target_pos != 0).float().sum(dim=1)
        over_slot_penalty = torch.clamp(active_count - self.max_slots, min=0.0) * 0.0005
        idle = (active_count == 0).float() * self.idle_penalty
        churn = turnover.sum(dim=1) * self.turnover_penalty
        # Multi-bar hold bonus: reward unrealized progress when kept
        kept = (target_pos != 0) & (target_pos == self.pos)
        hold_bonus = (
            torch.where(kept, target_pos * step_ret, torch.zeros_like(step_ret)).sum(dim=1)
            * self.hold_bonus_coef
            * slot_weight
        )

        opened_new = (target_pos != 0) & (target_pos != self.pos)
        kept_pos = kept
        self.entry_price = torch.where(opened_new, next_open, self.entry_price)
        self.time_in_pos = torch.where(
            opened_new,
            torch.ones_like(self.time_in_pos),
            torch.where(kept_pos, self.time_in_pos + 1.0, torch.zeros_like(self.time_in_pos)),
        )
        unrealized_next = torch.where(
            target_pos != 0,
            target_pos * (next_p - self.entry_price) / (self.entry_price + 1e-8),
            torch.zeros_like(next_p),
        )
        self.max_pnl = torch.where(
            opened_new,
            torch.zeros_like(self.max_pnl),
            torch.where(
                kept_pos,
                torch.maximum(self.max_pnl, unrealized_next),
                torch.zeros_like(self.max_pnl),
            ),
        )
        # Per-name underwater: punish holding losers past freeboard (common blow-up mode)
        drawdown_penalty = (
            torch.clamp(-unrealized_next - self.loss_cut_atr, min=0.0).sum(dim=1)
            * self.dd_penalty_coef
        )
        self.equity = self.equity * (1.0 + pnl_sum)
        self.peak_eq = torch.maximum(self.peak_eq, self.equity)
        eq_dd = (self.equity - self.peak_eq) / (self.peak_eq + 1e-8)
        equity_dd_penalty = (
            torch.clamp(-eq_dd - self.equity_dd_free, min=0.0) * self.equity_dd_coef
        )
        # Give-back: after a peak, punish locking in large reversals of open winners
        giveback = torch.clamp(self.max_pnl - unrealized_next, min=0.0)
        giveback_pen = (
            torch.where(kept_pos & (self.max_pnl > 0.01), giveback, torch.zeros_like(giveback))
            .sum(dim=1)
            * 0.01
            * self.dd_penalty_coef
        )
        # Variance tax → smoother equity path / higher Sharpe (μ/σ)
        # Extra weight on left-tail bars (blow-ups kill Sharpe hardest)
        vol_pen = self.vol_penalty_coef * (
            pnl_sum.pow(2) + 2.0 * torch.relu(-pnl_sum).pow(2)
        )
        self.pos = target_pos
        self.t += 1
        self.step_count += 1
        reward = (
            pnl_sum
            - over_slot_penalty
            - drawdown_penalty
            - equity_dd_penalty
            - giveback_pen
            - vol_pen
            - idle
            - churn
            + hold_bonus
        ) * 100.0
        # Keep PPO value targets stable (stage2 DD pens used to explode loss)
        reward = torch.clamp(reward, -8.0, 8.0)
        done = (self.step_count >= self.ep_len) | (self.equity <= 0.0)
        return reward, done

    def _reset_done(self, done):
        if done.any():
            done_idx = done.nonzero(as_tuple=True)[0]
            max_start = self.total_steps - self.ep_len - 2
            self.t[done_idx] = torch.randint(
                self.window_size, max_start, (len(done_idx),), device=self.device
            )
            self.step_count[done_idx] = 0
            self.pos[done_idx] = 0.0
            self.entry_price[done_idx] = 0.0
            self.time_in_pos[done_idx] = 0.0
            self.max_pnl[done_idx] = 0.0
            self.equity[done_idx] = 1.0
            self.peak_eq[done_idx] = 1.0
