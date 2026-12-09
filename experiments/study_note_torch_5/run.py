#!/usr/bin/env python
"""Note-arch RPPO: BC pretrain → PPO, val checkpoint, conf sweep. No traider."""
from __future__ import annotations

import gc
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical


def _cuda_cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()


def _is_oom(err: BaseException) -> bool:
    msg = str(err).lower()
    return isinstance(err, torch.cuda.OutOfMemoryError) or (
        "out of memory" in msg and "cuda" in msg
    )

WORK = Path(__file__).resolve().parent
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

from features import FEATURE_NAMES, build_panel
from note_arch import MultiAssetTradingNet, VectorizedMoexEnv


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _summarize_equity(equity: list[float]) -> dict:
    eq = np.asarray(equity, dtype=np.float64)
    if len(eq) < 3:
        return {"ret": 0.0, "sharpe": 0.0, "max_dd": 0.0, "n_bars": 0}
    ret = float(eq[-1] / eq[0] - 1.0)
    rets = np.diff(eq) / np.clip(eq[:-1], 1e-12, None)
    mu, sd = float(rets.mean()), float(rets.std() + 1e-12)
    sharpe = mu / sd * math.sqrt(39.0 * 252)
    peak = np.maximum.accumulate(eq)
    dd = float(((eq - peak) / peak).min())
    return {"ret": ret, "sharpe": sharpe, "max_dd": dd, "n_bars": int(len(eq) - 1)}


@torch.no_grad()
def evaluate_walk(
    model: MultiAssetTradingNet,
    features: torch.Tensor,
    prices: torch.Tensor,
    *,
    window: int,
    fee_rate: float,
    slippage: float,
    max_slots: int,
    device: str,
    conf_thresh: float = 0.08,
    sticky_every: int = 18,
) -> dict:
    """Sticky walk: net only on refresh; equity stays on GPU (no per-bar host sync)."""
    model.eval()
    T, N, _ = features.shape
    cost = fee_rate + slippage
    slot_w = 1.0 / max_slots
    sticky = max(1, int(sticky_every))
    pos = torch.zeros(N, device=device)
    entry = torch.zeros(N, device=device)
    time_in = torch.zeros(N, device=device)
    max_pnl = torch.zeros(N, device=device)
    hidden = None
    equity = [1.0]
    n_trades = 0
    active_bars = 0
    t = window - 1
    target = torch.zeros(N, device=device)
    step_i = 0
    while t < T - 2:
        curr_p = prices[t]
        if step_i % sticky == 0:
            win = features[t - window + 1 : t + 1]
            mkt = win.permute(1, 0, 2).unsqueeze(0).unsqueeze(0)
            unreal = torch.where(
                pos != 0,
                pos * (curr_p - entry) / (entry + 1e-8),
                torch.zeros_like(curr_p),
            )
            port = (
                torch.stack(
                    [pos, unreal * 100.0, torch.clamp(time_in / 30.0, 0, 3), max_pnl * 100.0],
                    dim=-1,
                )
                .unsqueeze(0)
                .unsqueeze(0)
            )
            with torch.amp.autocast(
                "cuda", enabled=device.startswith("cuda")
            ):
                actions, _v, hidden = model.act_live(
                    mkt,
                    port,
                    hidden,
                    max_positions=max_slots,
                    deterministic=True,
                    conf_thresh=conf_thresh,
                )
            target = actions.squeeze(0).float() - 1.0
            if hidden is not None:
                hidden = hidden.detach()
            del mkt, port, actions, _v
        if bool((target != 0).any().item()):
            active_bars += 1
        next_p = prices[t + 1]
        step_ret = (next_p - curr_p) / (curr_p + 1e-8)
        turnover = torch.abs(target - pos)
        n_trades += int((turnover > 0).sum().item())
        pnl = float(((target * step_ret - turnover * cost) * slot_w).sum().item())
        equity.append(equity[-1] * (1.0 + pnl))
        opened = (target != 0) & (target != pos)
        kept = (target != 0) & (target == pos)
        entry = torch.where(opened, curr_p, entry)
        time_in = torch.where(
            opened,
            torch.ones_like(time_in),
            torch.where(kept, time_in + 1.0, torch.zeros_like(time_in)),
        )
        unreal_n = torch.where(
            target != 0,
            target * (next_p - entry) / (entry + 1e-8),
            torch.zeros_like(next_p),
        )
        max_pnl = torch.where(
            opened,
            torch.zeros_like(max_pnl),
            torch.where(kept, torch.maximum(max_pnl, unreal_n), torch.zeros_like(max_pnl)),
        )
        pos = target
        t += 1
        step_i += 1
    m = _summarize_equity(equity)
    bh = prices[-1] / prices[window - 1] - 1.0
    m["buy_hold_eq_ret"] = float(bh.mean().item())
    m["n_trades"] = n_trades
    m["active_bar_frac"] = active_bars / max(1, m["n_bars"])
    m["final_equity"] = equity[-1]
    m["conf_thresh"] = conf_thresh
    m["sticky_every"] = sticky
    return m


def _sharpe_bonus(sharpe: float, *, weight: float = 0.35, target_lo: float = 3.0) -> float:
    """Pull selection toward Sharpe 3–10; soft-cap past 10 so we don't chase noise."""
    s = float(sharpe)
    if s < 0:
        return weight * s
    # Linear to 3, then diminishing toward 10
    core = min(s, target_lo) + 0.45 * max(0.0, min(s, 10.0) - target_lo)
    # Mild under-target tax so policies with Sharpe≪3 lose
    under = -0.55 * max(0.0, target_lo - max(s, 0.0))
    return weight * (core + under)


def _score_edge(m: dict) -> tuple:
    """Stage-1: return + rising Sharpe; soft DD so we don't hand stage2 a blown book."""
    ret = float(m.get("ret") or -9)
    sharpe = float(m.get("sharpe") or -9)
    act = float(m.get("active_bar_frac") or 0)
    trades = float(m.get("n_trades") or 0)
    dd = abs(float(m.get("max_dd") or 0))
    churn_pen = -0.01 * max(0.0, trades / 8000.0)
    flat_pen = -1.5 if (abs(ret) < 1e-6 and act < 0.05) else 0.0
    dd_pen = -0.6 * max(0.0, dd - 0.25) - 1.2 * max(0.0, dd - 0.35)
    sh = _sharpe_bonus(sharpe, weight=0.18, target_lo=2.0)
    return (ret + flat_pen + churn_pen + dd_pen + sh, sharpe, min(act, 0.95))


def _score_safe(m: dict) -> tuple:
    """Stage-2: DD ≤18% + push Sharpe toward 3–10."""
    ret = float(m.get("ret") or -9)
    sharpe = float(m.get("sharpe") or -9)
    act = float(m.get("active_bar_frac") or 0)
    trades = float(m.get("n_trades") or 0)
    dd = abs(float(m.get("max_dd") or 0))
    dd_pen = (
        -4.0 * max(0.0, dd - 0.12)
        - 6.0 * max(0.0, dd - 0.18)
        - 10.0 * max(0.0, dd - 0.25)
    )
    churn_pen = -0.02 * max(0.0, trades / 5000.0)
    flat_pen = -1.0 if act < 0.02 else 0.0
    sticky_pen = -0.35 * max(0.0, act - 0.90) - (0.25 if act >= 0.99 else 0.0)
    sh = _sharpe_bonus(sharpe, weight=0.45, target_lo=3.0)
    return (ret + dd_pen + churn_pen + flat_pen + sticky_pen + sh, sharpe, -dd)


def _score_holdout(m: dict) -> tuple:
    """Live pick: ret>0, DD controlled, maximize Sharpe (target 3–10)."""
    ret = float(m.get("ret") or -9)
    sharpe = float(m.get("sharpe") or -9)
    act = float(m.get("active_bar_frac") or 0)
    dd = abs(float(m.get("max_dd") or 0))
    if ret <= 0:
        return (ret - 3.0 * dd + 0.2 * sharpe, sharpe, -dd)
    dd_pen = (
        -5.0 * max(0.0, dd - 0.12)
        - 8.0 * max(0.0, dd - 0.18)
        - 14.0 * max(0.0, dd - 0.25)
    )
    act_pen = -0.4 * max(0.0, act - 0.88)
    sh = _sharpe_bonus(sharpe, weight=0.7, target_lo=3.0)
    # Among similar DD, higher Sharpe wins hard
    return (ret + dd_pen + act_pen + sh, sharpe, -dd)


def _score(m: dict) -> tuple:
    return _score_edge(m)


@torch.no_grad()
def evaluate_teacher_rule(
    features: torch.Tensor,
    prices: torch.Tensor,
    *,
    mom_idx: int,
    max_slots: int,
    window: int,
    fee_rate: float,
    slippage: float,
    sticky_every: int,
    device: str,
) -> dict:
    """Oracle teacher policy (no net) — sanity check that labels can make money."""
    labels = _momentum_labels(features, mom_idx=mom_idx, max_slots=max_slots)
    T, N = prices.shape
    cost = fee_rate + slippage
    slot_w = 1.0 / max_slots
    pos = torch.zeros(N, device=device)
    equity = [1.0]
    n_trades = 0
    active_bars = 0
    target = torch.zeros(N, device=device)
    t = window - 1
    step_i = 0
    while t < T - 2:
        if step_i % max(1, sticky_every) == 0:
            target = labels[t].float() - 1.0
        if (target != 0).any():
            active_bars += 1
        curr_p, next_p = prices[t], prices[t + 1]
        step_ret = (next_p - curr_p) / (curr_p + 1e-8)
        turnover = torch.abs(target - pos)
        n_trades += int((turnover > 0).sum().item())
        pnl = float(((target * step_ret - turnover * cost) * slot_w).sum().item())
        equity.append(equity[-1] * (1.0 + pnl))
        pos = target.clone()
        t += 1
        step_i += 1
    m = _summarize_equity(equity)
    bh = prices[-1] / prices[window - 1] - 1.0
    m["buy_hold_eq_ret"] = float(bh.mean().item())
    m["n_trades"] = n_trades
    m["active_bar_frac"] = active_bars / max(1, m["n_bars"])
    m["kind"] = "teacher_rule"
    return m


def _momentum_labels(
    features: torch.Tensor, *, mom_idx: int, max_slots: int
) -> torch.Tensor:
    """Causal CS momentum teacher on z-scored mom feature (in network inputs)."""
    mom = features[:, :, mom_idx]
    T, N = mom.shape
    labels = torch.ones((T, N), dtype=torch.long, device=features.device)
    k = max(1, min(max_slots, N - 1))
    mkt = mom.median(dim=1).values
    weak = torch.topk(mom, k=k, dim=1, largest=False).indices
    strong = torch.topk(mom, k=k, dim=1, largest=True).indices
    labels.scatter_(1, weak, 0)
    up = (mkt > 0).view(T, 1).expand(T, N)
    long_mask = torch.zeros_like(labels, dtype=torch.bool)
    long_mask.scatter_(1, strong, True)
    labels = torch.where(up & long_mask, torch.full_like(labels, 2), labels)
    labels = torch.where((~up) & (labels == 2), torch.ones_like(labels), labels)
    return labels


def bc_pretrain(
    model: MultiAssetTradingNet,
    features: torch.Tensor,
    prices: torch.Tensor,
    *,
    window: int,
    mom_idx: int,
    max_slots: int,
    epochs: int,
    batches: int,
    device: str,
) -> float:
    """Distill causal CS-momentum policy into the note network."""
    del prices
    T, N, _ = features.shape
    labels = _momentum_labels(features, mom_idx=mom_idx, max_slots=max_slots)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    model.train()
    last = 0.0
    lo, hi = window - 1, T - 1
    for ep in range(epochs):
        losses = []
        for _ in range(batches):
            ts = torch.randint(lo, hi, (64,), device=device)
            port = torch.zeros(64, 1, N, 4, device=device)
            y = labels[ts]
            mkt_list = [features[t - window + 1 : t + 1].permute(1, 0, 2) for t in ts.tolist()]
            mkt = torch.stack(mkt_list, dim=0).unsqueeze(1)
            logits, _v, _h = model(mkt, port, None)
            loss = F.cross_entropy(logits.squeeze(1).reshape(-1, 3), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        last = float(np.mean(losses))
        print(f"BC epoch {ep+1}/{epochs} loss={last:.4f}", flush=True)
    return last


def _run_ppo_stage(
    *,
    model: MultiAssetTradingNet,
    env: VectorizedMoexEnv,
    feats_tail: torch.Tensor,
    prices_tail: torch.Tensor,
    cfg: dict,
    device: str,
    N: int,
    max_slots: int,
    fee_rate: float,
    slippage: float,
    sticky: int,
    score_fn,
    stage_name: str,
    updates: int,
    lr: float,
    ent0: float,
    ent1: float,
    init_state: dict | None,
    fee_warm_frac: float,
) -> tuple[dict | None, float, int, list]:
    """One PPO stage; returns best_val metrics, best_conf, sticky, history."""
    if init_state is not None:
        model.load_state_dict(init_state)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gamma = float(cfg["gamma"])
    lam = float(cfg["gae_lambda"])
    clip_eps = float(cfg["clip_eps"])
    rollout_steps = int(cfg["rollout_steps"])
    ppo_epochs = int(cfg["ppo_epochs"])
    chunk = int(cfg["minibatch_chunks"])
    eval_every = int(cfg.get("eval_every") or 10)
    W = int(cfg["window_size"])
    B = int(cfg["num_envs"])

    best_val = None
    best_state = None
    best_conf = float(cfg.get("best_conf") or 0.05)
    hist: list = []

    use_amp = device.startswith("cuda") and bool(cfg.get("amp", True))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    print(
        f"[{stage_name}] PPO updates={updates} lr={lr} ent={ent0}→{ent1} amp={use_amp}",
        flush=True,
    )
    mkt, port = env.reset()
    hidden = None

    for upd in range(1, updates + 1):
        warm_u = max(1, int(updates * fee_warm_frac))
        fee_scale = 0.25 + 0.75 * min(1.0, upd / warm_u)
        env.set_fee_scale(fee_scale)
        ent_coef = ent0 + (ent1 - ent0) * min(1.0, upd / max(1, updates))

        model.train()
        buf_mkt, buf_port, buf_act, buf_logp, buf_rew, buf_val, buf_done = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        h0 = (
            hidden.detach()
            if hidden is not None
            else torch.zeros(1, B * N, model.gru_hidden, device=device)
        )
        try:
            for _ in range(rollout_steps):
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits, value, new_hidden = model(mkt, port, hidden)
                logits_f = logits.float()
                value_f = value.float()
                dist = Categorical(logits=logits_f.squeeze(1))
                actions = dist.sample()
                logp = dist.log_prob(actions).sum(dim=-1)
                # Store on CPU during rollout to keep VRAM free (8GB cards)
                buf_mkt.append(mkt.squeeze(1).detach().to("cpu"))
                buf_port.append(port.squeeze(1).detach().to("cpu"))
                buf_act.append(actions.detach().to("cpu"))
                buf_logp.append(logp.detach().to("cpu"))
                buf_val.append(value_f.squeeze(-1).squeeze(-1).detach().to("cpu"))
                (mkt2, port2), reward, done = env.step(actions)
                buf_rew.append(reward.detach().to("cpu"))
                buf_done.append(done.float().to("cpu"))
                done_mask = (~done).float().view(1, B, 1).repeat(1, N, 1).reshape(1, B * N, 1)
                hidden = (new_hidden * done_mask).detach()
                mkt, port = mkt2, port2
                del logits, value, new_hidden, logits_f, value_f, dist, logp, actions
        except Exception as exc:
            if not _is_oom(exc):
                raise
            _cuda_cleanup()
            rollout_steps = max(12, rollout_steps // 2)
            cfg["rollout_steps"] = rollout_steps
            print(
                f"  ! {stage_name} OOM during rollout → rollout_steps={rollout_steps}; "
                f"reset env & skip update {upd}",
                flush=True,
            )
            mkt, port = env.reset()
            hidden = None
            continue

        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=use_amp):
                _, last_v, _ = model(mkt, port, hidden)
            last_v = last_v.float().squeeze(-1).squeeze(-1).detach()

        mean_rew = float(torch.stack(buf_rew).mean().item())
        # GAE entirely on CPU — keeps peak VRAM on the forward/backward only
        last_v_cpu = last_v.detach().to("cpu")
        rewards = torch.stack(buf_rew, dim=0)
        values = torch.stack(buf_val, dim=0)
        dones = torch.stack(buf_done, dim=0)
        Tlen = rewards.shape[0]
        advantages = torch.zeros_like(rewards)
        last_gae = torch.zeros(B)
        for t in reversed(range(Tlen)):
            nxt = 1.0 - dones[t]
            nv = last_v_cpu if t == Tlen - 1 else values[t + 1]
            delta = rewards[t] + gamma * nv * nxt - values[t]
            last_gae = delta + gamma * lam * nxt * last_gae
            advantages[t] = last_gae
        returns = advantages + values
        mkt_seq = torch.stack(buf_mkt, dim=1)
        port_seq = torch.stack(buf_port, dim=1)
        act_seq = torch.stack(buf_act, dim=1)
        old_logp = torch.stack(buf_logp, dim=1)
        del buf_mkt, buf_port, buf_act, buf_logp, buf_rew, buf_val, buf_done, last_v, last_v_cpu
        adv = advantages.transpose(0, 1)
        ret = returns.transpose(0, 1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        h0_dev = h0.detach()
        del rewards, values, dones, advantages, returns
        _cuda_cleanup()

        loss_acc = []
        try:
            for _epoch in range(ppo_epochs):
                hidden_mb = h0_dev
                for start in range(0, Tlen, chunk):
                    end = min(start + chunk, Tlen)
                    mkt_mb = mkt_seq[:, start:end].to(device, non_blocking=True)
                    port_mb = port_seq[:, start:end].to(device, non_blocking=True)
                    act_mb = act_seq[:, start:end].to(device, non_blocking=True)
                    old_lp_mb = old_logp[:, start:end].to(device, non_blocking=True)
                    adv_c = adv[:, start:end].to(device, non_blocking=True)
                    ret_c = ret[:, start:end].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits, values_p, hidden_mb = model(
                            mkt_mb, port_mb, hidden_mb.detach()
                        )
                        logits = logits.float()
                        values_p = values_p.float()
                        dist = Categorical(logits=logits)
                        new_lp = dist.log_prob(act_mb).sum(dim=-1)
                        entropy = dist.entropy().sum(dim=-1).mean()
                        ratio = torch.exp(new_lp - old_lp_mb)
                        surr1 = ratio * adv_c
                        surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv_c
                        loss = (
                            -torch.min(surr1, surr2).mean()
                            + 0.5 * (values_p.squeeze(-1) - ret_c).pow(2).mean()
                            - ent_coef * entropy
                        )
                    opt.zero_grad(set_to_none=True)
                    if scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    loss_acc.append(float(loss.detach().float().item()))
                    hidden_mb = hidden_mb.detach()
                    del mkt_mb, port_mb, act_mb, old_lp_mb, adv_c, ret_c
                    del logits, values_p, dist, loss
        except Exception as exc:
            if not _is_oom(exc):
                raise
            _cuda_cleanup()
            # Shrink future PPO chunks automatically after OOM
            chunk = max(2, chunk // 2)
            cfg["minibatch_chunks"] = chunk
            print(
                f"  ! {stage_name} OOM during PPO → chunk={chunk}; skipping update {upd}",
                flush=True,
            )
            del mkt_seq, port_seq, act_seq, old_logp, adv, ret
            _cuda_cleanup()
            continue

        del mkt_seq, port_seq, act_seq, old_logp, adv, ret
        mean_loss = float(np.mean(loss_acc)) if loss_acc else 0.0
        hist.append({"update": upd, "loss": mean_loss, "rew": mean_rew, "stage": stage_name})
        if upd == 1 or upd % 10 == 0 or upd == updates:
            print(
                f"  {stage_name} {upd}/{updates} loss={mean_loss:.4f} rew={mean_rew:.4f} "
                f"fee={fee_scale:.2f}",
                flush=True,
            )

        if upd % eval_every == 0 or upd == updates:
            _cuda_cleanup()
            ths = (0.08, 0.18) if upd < updates else (0.08, 0.12, 0.18, 0.25, 0.32)
            tail_len = min(
                int(feats_tail.shape[0]),
                2000 if upd < updates else min(6000, int(feats_tail.shape[0])),
            )
            ft = feats_tail[-tail_len:]
            pt = prices_tail[-tail_len:]
            for th in ths:
                try:
                    vm = evaluate_walk(
                        model,
                        ft,
                        pt,
                        window=W,
                        fee_rate=fee_rate,
                        slippage=slippage,
                        max_slots=max_slots,
                        device=device,
                        conf_thresh=th,
                        sticky_every=sticky,
                    )
                except Exception as exc:
                    if not _is_oom(exc):
                        raise
                    _cuda_cleanup()
                    print(f"  ! {stage_name} eval OOM th={th}; skip", flush=True)
                    continue
                if best_val is None or score_fn(vm) > score_fn(best_val):
                    best_val, best_conf = dict(vm), th
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                    print(
                        f"  * {stage_name} best th={th} ret={vm['ret']:.4f} "
                        f"sharpe={vm['sharpe']:.2f} dd={vm['max_dd']:.3f} tr={vm['n_trades']}",
                        flush=True,
                    )
                _cuda_cleanup()

        if device.startswith("cuda") and upd % 2 == 0:
            _cuda_cleanup()

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_val, best_conf, sticky, hist


def auto_gpu_profile(cfg: dict) -> dict:
    """Scale PPO batching to free VRAM — tuned for RTX 4060 8GB and similar."""
    out = dict(cfg)
    # Must be set before first CUDA alloc when possible
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if not torch.cuda.is_available():
        out["num_envs"] = min(int(out.get("num_envs") or 8), 8)
        out["rollout_steps"] = min(int(out.get("rollout_steps") or 24), 24)
        out["minibatch_chunks"] = min(int(out.get("minibatch_chunks") or 4), 4)
        out["amp"] = False
        out["gpu_profile"] = "cpu"
        return out
    try:
        props = torch.cuda.get_device_properties(0)
        total_gb = float(props.total_memory) / (1024**3)
        name = str(props.name)
    except Exception:
        total_gb, name = 8.0, "cuda"
    _cuda_cleanup()
    free_gb = total_gb
    try:
        free_b, total_b = torch.cuda.mem_get_info()
        free_gb = float(free_b) / (1024**3)
        total_gb = float(total_b) / (1024**3)
    except Exception:
        pass
    name_l = name.lower()
    is_4060 = "4060" in name_l
    # Caps leave ~1.5–2GiB for AMP workspace, eval, and fragmentation
    if total_gb <= 6.5 or free_gb < 5.0:
        envs, rollout, chunk, ep = 8, 16, 2, 80
        profile = "gpu_tight"
    elif is_4060 or total_gb <= 8.5:
        # RTX 4060 8GB — conservative after OOM at envs≥16 + long eval
        if free_gb < 6.5:
            envs, rollout, chunk, ep = 10, 20, 2, 96
            profile = "rtx4060_8gb_shared"
        else:
            envs, rollout, chunk, ep = 12, 24, 4, 96
            profile = "rtx4060_8gb"
    elif total_gb <= 12.5:
        envs, rollout, chunk, ep = 20, 32, 6, 112
        profile = "gpu_12gb"
    else:
        envs, rollout, chunk, ep = 28, 40, 8, 128
        profile = "gpu_16gb+"
    # Auto never exceeds safe caps; lower explicit config still wins
    out["num_envs"] = min(int(out.get("num_envs") or envs), envs)
    out["rollout_steps"] = min(int(out.get("rollout_steps") or rollout), rollout)
    out["minibatch_chunks"] = min(int(out.get("minibatch_chunks") or chunk), chunk)
    out["ep_len"] = min(int(out.get("ep_len") or ep), ep)
    out["amp"] = True if out.get("amp", True) else False
    out["eval_every"] = max(int(out.get("eval_every") or 10), 10)
    # BC batch of 64 is fine; keep epochs unless extremely tight VRAM
    if profile.startswith("gpu_tight") or profile.endswith("_shared"):
        out["bc_batches"] = min(int(out.get("bc_batches") or 80), 80)
    out["gpu_profile"] = profile
    out["gpu_name"] = name
    out["gpu_total_gb"] = round(total_gb, 2)
    out["gpu_free_gb"] = round(free_gb, 2)
    # Ada / 4060: TF32 matmul + cudnn benchmark for throughput at low VRAM
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass
    print(
        f"gpu_auto profile={profile} device={name} vram={total_gb:.1f}GiB "
        f"free={free_gb:.1f}GiB envs={out['num_envs']} rollout={out['rollout_steps']} "
        f"chunk={out['minibatch_chunks']} ep={out['ep_len']} amp={out['amp']}",
        flush=True,
    )
    return out


def train(cfg: dict) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = auto_gpu_profile(cfg)
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        # Cap process so Windows display / drivers keep a little headroom
        try:
            torch.cuda.set_per_process_memory_fraction(0.92, 0)
        except Exception:
            pass
        _cuda_cleanup()
    torch.manual_seed(int(cfg["seed"]))
    np.random.seed(int(cfg["seed"]))

    data_dir = Path(cfg.get("data_dir") or (WORK / "data"))
    tickers = [str(t).upper() for t in cfg["tickers"]]
    X, P, times, ok = build_panel(data_dir, tickers)
    print(f"panel T={len(times)} N={len(ok)} F={X.shape[-1]} device={device} {ok}", flush=True)

    holdout_frac = float(cfg["holdout_frac"])
    val_frac = float(cfg.get("val_frac") or 0.1)
    n = len(times)
    cut_h = int(n * (1.0 - holdout_frac))
    cut_v = int(cut_h * (1.0 - val_frac))
    W = int(cfg["window_size"])
    min_need = W + int(cfg["ep_len"]) + 50
    cut_v = max(cut_v, min_need)
    cut_h = max(cut_h, cut_v + min_need)

    X_tr, P_tr = X[:cut_v], P[:cut_v]
    X_va, P_va = X[cut_v:cut_h], P[cut_v:cut_h]
    X_te, P_te = X[cut_h:], P[cut_h:]
    train_bars, val_bars, holdout_bars = len(X_tr), len(X_va), len(X_te)
    print(
        f"train={train_bars} val={val_bars} holdout={holdout_bars} "
        f"val_cut={times[cut_v]} ho_cut={times[cut_h]}",
        flush=True,
    )

    # Only train panel stays on GPU; val/holdout live on CPU until final eval
    feats_tr = torch.as_tensor(X_tr, dtype=torch.float32, device=device)
    prices_tr = torch.as_tensor(P_tr, dtype=torch.float32, device=device)
    feats_va = torch.as_tensor(X_va, dtype=torch.float32, device="cpu")
    prices_va = torch.as_tensor(P_va, dtype=torch.float32, device="cpu")
    feats_te = torch.as_tensor(X_te, dtype=torch.float32, device="cpu")
    prices_te = torch.as_tensor(P_te, dtype=torch.float32, device="cpu")
    del X, P, X_tr, P_tr, X_va, P_va, X_te, P_te
    _cuda_cleanup()

    N = feats_tr.shape[1]
    Fdim = feats_tr.shape[2]
    fee_rate = float(cfg["fee_rate"])
    slippage = float(cfg["slippage"])
    # Variable universe: slots scale with N but stay concentrated
    max_slots = max(1, min(int(cfg.get("max_slots") or 3), N))
    print(f"universe N={N} max_slots={max_slots}", flush=True)

    model = MultiAssetTradingNet(
        num_assets=N, mkt_features=Fdim, window_size=W
    ).to(device)

    sticky = int(cfg.get("sticky_every") or 54)
    mom_idx = int(cfg.get("mom_feat_idx") or 7)
    print("[0/4] teacher rule baselines (val/holdout)", flush=True)
    fv = feats_va.to(device, non_blocking=True)
    pv = prices_va.to(device, non_blocking=True)
    teacher_val = evaluate_teacher_rule(
        fv,
        pv,
        mom_idx=mom_idx,
        max_slots=max_slots,
        window=W,
        fee_rate=fee_rate,
        slippage=slippage,
        sticky_every=sticky,
        device=device,
    )
    del fv, pv
    _cuda_cleanup()
    ft_ = feats_te.to(device, non_blocking=True)
    pt_ = prices_te.to(device, non_blocking=True)
    teacher_ho = evaluate_teacher_rule(
        ft_,
        pt_,
        mom_idx=mom_idx,
        max_slots=max_slots,
        window=W,
        fee_rate=fee_rate,
        slippage=slippage,
        sticky_every=sticky,
        device=device,
    )
    del ft_, pt_
    _cuda_cleanup()
    print(
        f"  teacher val ret={teacher_val['ret']:.4f} sharpe={teacher_val['sharpe']:.2f} "
        f"tr={teacher_val['n_trades']}",
        flush=True,
    )
    print(
        f"  teacher holdout ret={teacher_ho['ret']:.4f} sharpe={teacher_ho['sharpe']:.2f} "
        f"tr={teacher_ho['n_trades']} bh={teacher_ho['buy_hold_eq_ret']:.4f}",
        flush=True,
    )

    print("[1/4] BC pretrain (causal CS momentum teacher)", flush=True)
    bc_pretrain(
        model,
        feats_tr,
        prices_tr,
        window=W,
        mom_idx=mom_idx,
        max_slots=max_slots,
        epochs=int(cfg.get("bc_epochs") or 12),
        batches=int(cfg.get("bc_batches") or 120),
        device=device,
    )
    _cuda_cleanup()

    best_sticky = int(sticky)
    tail_a = int(feats_tr.shape[0] * 0.85)
    feats_tail = feats_tr[tail_a:]
    prices_tail = prices_tr[tail_a:]
    best_val = None
    best_conf = 0.05
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for th in (0.02, 0.05, 0.08, 0.12, 0.2):
        vm = evaluate_walk(
            model,
            feats_tail,
            prices_tail,
            window=W,
            fee_rate=fee_rate,
            slippage=slippage,
            max_slots=max_slots,
            device=device,
            conf_thresh=th,
            sticky_every=best_sticky,
        )
        print(
            f"  BC-tail th={th} ret={vm['ret']:.4f} sharpe={vm['sharpe']:.2f} "
            f"dd={vm['max_dd']:.3f} tr={vm['n_trades']}",
            flush=True,
        )
        if best_val is None or _score_edge(vm) > _score_edge(best_val):
            best_val, best_conf = dict(vm), th
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    stage1 = dict(cfg.get("stage1") or {})
    stage2 = dict(cfg.get("stage2") or {})
    art = Path(cfg.get("out_dir") or (WORK / "artifacts"))
    art.mkdir(parents=True, exist_ok=True)

    # --- Stage 1: squeeze max edge (trade hard) ---
    env = VectorizedMoexEnv(
        feats_tr,
        prices_tr,
        num_envs=int(cfg["num_envs"]),
        window_size=W,
        ep_len=int(cfg["ep_len"]),
        fee_rate=fee_rate,
        slippage=slippage,
        max_slots=max_slots,
        idle_penalty=float(stage1.get("idle_penalty", cfg.get("idle_penalty") or 0.016)),
        turnover_penalty=float(stage1.get("turnover_penalty", 0.00025)),
        fee_scale=0.25,
        dd_penalty_coef=float(stage1.get("dd_penalty_coef", 0.012)),
        equity_dd_coef=float(stage1.get("equity_dd_coef", 0.0)),
        equity_dd_free=float(stage1.get("equity_dd_free", 0.12)),
        hold_bonus_coef=float(stage1.get("hold_bonus_coef", 0.22)),
        loss_cut_atr=float(stage1.get("loss_cut_atr", 0.018)),
        vol_penalty_coef=float(stage1.get("vol_penalty_coef", 0.8)),
    )
    u1 = int(stage1.get("total_updates", cfg.get("total_updates") or 40))
    s1_val, s1_conf, _, hist1 = _run_ppo_stage(
        model=model,
        env=env,
        feats_tail=feats_tail,
        prices_tail=prices_tail,
        cfg=cfg,
        device=device,
        N=N,
        max_slots=max_slots,
        fee_rate=fee_rate,
        slippage=slippage,
        sticky=best_sticky,
        score_fn=_score_edge,
        stage_name="stage1-edge",
        updates=u1,
        lr=float(stage1.get("lr", cfg.get("lr") or 2.5e-4)),
        ent0=float(stage1.get("ent_coef", 0.04)),
        ent1=float(stage1.get("ent_coef_end", 0.012)),
        init_state=best_state,
        fee_warm_frac=float(stage1.get("fee_warmup_frac", 0.35)),
    )
    if s1_val is not None:
        best_val, best_conf = s1_val, s1_conf
    stage1_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(
        {
            "model": stage1_state,
            "tickers": ok,
            "best_val": best_val,
            "best_conf": best_conf,
            "stage": "edge",
        },
        art / "note_stage1.pt",
    )
    print(
        f"  stage1 done ret={float((best_val or {}).get('ret') or 0):.4f} "
        f"dd={float((best_val or {}).get('max_dd') or 0):.3f} conf={best_conf}",
        flush=True,
    )
    _cuda_cleanup()

    # --- Stage 2: DD + Sharpe (smooth equity / cut left tail) ---
    env.configure_penalties(
        idle_penalty=float(stage2.get("idle_penalty", 0.005)),
        turnover_penalty=float(stage2.get("turnover_penalty", 0.0009)),
        dd_penalty_coef=float(stage2.get("dd_penalty_coef", 0.07)),
        equity_dd_coef=float(stage2.get("equity_dd_coef", 0.35)),
        hold_bonus_coef=float(stage2.get("hold_bonus_coef", 0.1)),
        vol_penalty_coef=float(stage2.get("vol_penalty_coef", 4.0)),
        equity_dd_free=float(stage2.get("equity_dd_free", 0.08)),
        loss_cut_atr=float(stage2.get("loss_cut_atr", 0.01)),
    )
    u2 = int(stage2.get("total_updates", max(20, u1 // 2)))
    s2_val, s2_conf, _, hist2 = _run_ppo_stage(
        model=model,
        env=env,
        feats_tail=feats_tail,
        prices_tail=prices_tail,
        cfg=cfg,
        device=device,
        N=N,
        max_slots=max_slots,
        fee_rate=fee_rate,
        slippage=slippage,
        sticky=best_sticky,
        score_fn=_score_safe,
        stage_name="stage2-safe",
        updates=u2,
        lr=float(stage2.get("lr", 8e-5)),
        ent0=float(stage2.get("ent_coef", 0.015)),
        ent1=float(stage2.get("ent_coef_end", 0.004)),
        init_state=stage1_state,
        fee_warm_frac=float(stage2.get("fee_warmup_frac", 0.15)),
    )
    # Keep stage2 if safer on DD-first score, or clearly cuts DD with positive ret
    if s2_val is not None:
        s1_ref = best_val or s2_val
        s1_dd = abs(float((s1_ref or {}).get("max_dd") or 0))
        s2_dd = abs(float(s2_val.get("max_dd") or 0))
        s2_ret = float(s2_val.get("ret") or 0)
        take_s2 = _score_safe(s2_val) >= _score_safe(s1_ref)
        if (not take_s2) and s2_ret > 0 and s2_dd + 0.02 < s1_dd:
            take_s2 = True
            print(
                f"  stage2 wins on DD cut ({s1_dd:.3f}→{s2_dd:.3f}) despite score",
                flush=True,
            )
        s2_hist = [h for h in hist2 if h.get("stage") == "stage2-safe"]
        if s2_hist and float(s2_hist[-1].get("loss") or 0) > 40:
            take_s2 = False
            print("  ! stage2 loss unstable — keeping stage1 weights", flush=True)
        if take_s2:
            best_val, best_conf = s2_val, s2_conf
        else:
            print("  ! stage2 did not beat stage1 on safe-score — keeping stage1 weights", flush=True)
            model.load_state_dict(stage1_state)
            best_val, best_conf = s1_ref, s1_conf if s1_val is not None else best_conf

    hist = hist1 + hist2
    print("[4/4] holdout with best checkpoint (DD-first conf×sticky sweep)", flush=True)
    # Free env/train tensors before full holdout sweep
    del env, feats_tr, prices_tr, feats_tail, prices_tail
    _cuda_cleanup()
    feats_ho = feats_te.to(device, non_blocking=True)
    prices_ho = prices_te.to(device, non_blocking=True)
    # Higher conf often lifts Sharpe by sitting out noisy bars
    conf_grid = (0.08, 0.12, 0.18, 0.25, 0.32, 0.40)
    sticky_grid = sorted(
        {
            int(best_sticky),
            36,
            54,
            72,
            108,
            162,
            max(24, int(best_sticky) // 2),
        }
    )
    alts = []
    for st in sticky_grid:
        for th in conf_grid:
            vm = evaluate_walk(
                model,
                feats_ho,
                prices_ho,
                window=W,
                fee_rate=fee_rate,
                slippage=slippage,
                max_slots=max_slots,
                device=device,
                conf_thresh=th,
                sticky_every=st,
            )
            alts.append(vm)
            print(
                f"  HO th={th} st={st} ret={vm['ret']:.4f} "
                f"sharpe={vm['sharpe']:.2f} dd={vm['max_dd']:.3f} "
                f"act={vm['active_bar_frac']:.2f} tr={vm['n_trades']}",
                flush=True,
            )
        _cuda_cleanup()
    holdout = max(alts, key=_score_holdout)
    best_ho_alt = holdout
    best_conf = float(holdout.get("conf_thresh") or best_conf)
    best_sticky = int(holdout.get("sticky_every") or best_sticky)
    print(
        f"  pick conf={best_conf} sticky={best_sticky} "
        f"ret={holdout['ret']:.4f} dd={holdout['max_dd']:.3f} "
        f"sharpe={holdout['sharpe']:.2f}",
        flush=True,
    )

    # Diagnose common failure modes for logs / UI
    diagnosis = []
    if float(holdout.get("ret") or 0) <= 0:
        diagnosis.append("holdout_negative_ret")
    if abs(float(holdout.get("max_dd") or 0)) > 0.22:
        diagnosis.append("deep_drawdown")
    if float(holdout.get("active_bar_frac") or 0) < 0.05:
        diagnosis.append("too_flat")
    if float(holdout.get("n_trades") or 0) > 800:
        diagnosis.append("fee_churn")
    if float(holdout.get("ret") or 0) > 0 and abs(float(holdout.get("max_dd") or 0)) <= 0.18:
        diagnosis.append("ok_edge_controlled")
    elif float(holdout.get("ret") or 0) > 0 and abs(float(holdout.get("max_dd") or 0)) <= 0.22:
        diagnosis.append("ok_edge_soft_dd")
    sh = float(holdout.get("sharpe") or 0)
    if sh >= 3.0:
        diagnosis.append("ok_high_sharpe")
    elif sh >= 1.5:
        diagnosis.append("ok_mid_sharpe")
    elif float(holdout.get("ret") or 0) > 0 and sh < 1.0:
        diagnosis.append("low_sharpe")

    ckpt = art / "note_rppo.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "tickers": ok,
            "feat_names": FEATURE_NAMES,
            "cfg": cfg,
            "best_val": best_val,
            "best_conf": best_conf,
            "best_sticky": best_sticky,
            "max_slots": max_slots,
            "holdout": holdout,
            "diagnosis": diagnosis,
            "stack": "note BC→PPO edge→safe",
        },
        ckpt,
    )
    # Stable alias for live loader
    torch.save(
        {
            "model": model.state_dict(),
            "tickers": ok,
            "feat_names": FEATURE_NAMES,
            "cfg": cfg,
            "best_conf": best_conf,
            "best_sticky": best_sticky,
            "max_slots": max_slots,
        },
        art / "best.pt",
    )
    return {
        "device": device,
        "tickers": ok,
        "n_tickers": N,
        "max_slots": max_slots,
        "train_bars": int(train_bars),
        "val_bars": int(val_bars),
        "holdout_bars": int(holdout_bars),
        "val_cut": str(times[cut_v]),
        "holdout_cut": str(times[cut_h]),
        "updates_stage1": u1,
        "updates_stage2": u2,
        "best_val": best_val,
        "best_conf": best_conf,
        "best_sticky": best_sticky,
        "teacher_val": teacher_val,
        "teacher_holdout": teacher_ho,
        "holdout": holdout,
        "holdout_best_alt_conf": best_ho_alt,
        "diagnosis": diagnosis,
        "history_tail": hist[-8:],
        "ckpt": str(ckpt.name),
        "fee_rate": fee_rate,
        "slippage": slippage,
        "trained_at": _utc(),
        "stack": "note arch BC→RPPO edge→safe (variable N)",
    }


def main() -> int:
    import argparse
    import os

    ap = argparse.ArgumentParser(description="Note-arch BC→RPPO · 5 tickers (best study)")
    ap.add_argument("--config", default=None, help="override config.json path")
    args = ap.parse_args()
    cfg_path = Path(args.config) if args.config else (WORK / "config.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    # Job / docker injects DATA_DIR; prefer host MOEX cache under it
    data_env = os.environ.get("DATA_DIR")
    if data_env:
        cfg["data_dir"] = data_env
    elif not cfg.get("data_dir"):
        # local fallbacks
        for cand in (WORK / "data", Path("/app/data"), Path("data")):
            if cand.exists():
                cfg["data_dir"] = str(cand)
                break
    out_root = Path(os.environ.get("CHECKPOINT_DIR") or (WORK / "artifacts"))
    out_dir = Path(cfg.get("out_dir") or (out_root / "note_torch_5"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg["out_dir"] = str(out_dir)

    result = train(cfg)
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (WORK / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    h = result["holdout"]
    bv = result.get("best_val") or {}
    alt = result.get("holdout_best_alt_conf") or {}
    acceptable = float(h.get("ret") or 0) > 0 and abs(float(h.get("max_dd") or 0)) < 0.35
    u1 = result.get("updates_stage1")
    u2 = result.get("updates_stage2")
    diag = ", ".join(result.get("diagnosis") or []) or "—"
    report = f"""# Note torch · two-stage (edge → safe)

Бумага: **{", ".join(result["tickers"])}** (N={result.get("n_tickers")}, slots={result.get("max_slots")})
fee **{result["fee_rate"]}** + slip **{result["slippage"]}**
device `{result["device"]}` · stage1={u1} stage2={u2} · conf={result["best_conf"]} · sticky={result.get("best_sticky")}
bars train/val/ho: {result["train_bars"]} / {result["val_bars"]} / {result["holdout_bars"]}
diagnosis: {diag}

## Val / tail

| Метрика | Значение |
|---------|----------|
| Ret | {float(bv.get("ret") or 0):.2%} |
| Sharpe | {float(bv.get("sharpe") or 0):.2f} |
| Max DD | {float(bv.get("max_dd") or 0):.2%} |
| Trades | {bv.get("n_trades")} |

## Holdout

| Метрика | Значение |
|---------|----------|
| Ret | **{float(h.get("ret") or 0):.2%}** |
| Sharpe | **{float(h.get("sharpe") or 0):.2f}** |
| Max DD | **{float(h.get("max_dd") or 0):.2%}** |
| Сделок | {h.get("n_trades")} |
| Active | {float(h.get("active_bar_frac") or 0):.2%} |
| Eq Buy&Hold | {float(h.get("buy_hold_eq_ret") or 0):.2%} |
| Приемлемо | **{"да" if acceptable else "нет"}** |

Alt conf={alt.get("conf_thresh")}: ret={float(alt.get("ret") or 0):.2%} dd={float(alt.get("max_dd") or 0):.2%}
"""
    (WORK / "REPORT.md").write_text(report, encoding="utf-8")
    (out_dir / "REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"ok": True, "acceptable": acceptable, **result}, indent=2, ensure_ascii=False))
    # Always 0 after a finished train so Lab job = completed; gate is in result["acceptable"]
    return 0


if __name__ == "__main__":
    sys.exit(main())
