"""Note-arch RPPO: BC pretrain, PPO, validation selection and fixed holdout."""
from __future__ import annotations

import gc
import json
import math
import os
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical


def _cuda_cleanup() -> None:
    if not torch.cuda.is_available():
        return
    gc.collect()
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

from .architecture import MultiAssetTradingNet, VectorizedMoexEnv, next_open_pnl
from .features import FEATURE_NAMES, build_execution_panel


MIN_ACTIVE_BAR_FRAC = 0.02
MIN_TRADES = 2
MAX_VALIDATION_DRAWDOWN = 0.22
SHARPE_TARGET = (5.0, 10.0)


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _summarize_equity(equity: list[float], day_ids: np.ndarray | None = None) -> dict:
    eq = np.asarray(equity, dtype=np.float64)
    ret = float(eq[-1] / eq[0] - 1.0)
    if day_ids is None:
        marked = eq
        scale = 1.0
    else:
        if len(day_ids) != len(eq) - 1:
            raise ValueError("one session required per realized equity mark")
        day_end = np.r_[day_ids[1:] != day_ids[:-1], True] if len(day_ids) else []
        marked = np.r_[eq[0], eq[1:][day_end]]
        scale = math.sqrt(252.0)
    previous = marked[:-1]
    rets = np.divide(
        np.diff(marked), previous, out=np.zeros_like(previous), where=previous > 0
    )
    sd = float(rets.std(ddof=1)) if len(rets) >= 2 else 0.0
    sharpe = float(rets.mean() / sd * scale) if sd > 1e-12 else 0.0
    peak = np.maximum.accumulate(eq)
    dd = float(((eq - peak) / peak).min())
    return {
        "ret": ret,
        "sharpe": sharpe,
        "max_dd": dd,
        "n_bars": len(eq) - 1,
        "n_days": len(rets) if day_ids is not None else None,
    }


def _session_subwindows(equity: list[float], day_ids: np.ndarray, count: int) -> list[dict]:
    """Split consecutive realized sessions without resetting the portfolio path."""
    starts = np.r_[0, np.flatnonzero(day_ids[1:] != day_ids[:-1]) + 1, len(day_ids)]
    sessions = len(starts) - 1
    if sessions < 2 * count:
        raise ValueError(f"NoteTorch validation needs at least {2 * count} scored sessions")
    metrics = []
    for window in np.array_split(np.arange(sessions), count):
        begin, end = int(starts[window[0]]), int(starts[window[-1] + 1])
        if equity[begin] <= 0:
            metrics.append({"ret": 0.0, "sharpe": 0.0, "max_dd": 0.0, "n_days": len(window)})
        else:
            metrics.append(_summarize_equity(equity[begin : end + 1], day_ids[begin:end]))
    return metrics


def _session_ids(times) -> np.ndarray:
    import pandas as pd

    idx = pd.DatetimeIndex(times)
    if idx.tz is not None:
        idx = idx.tz_convert("Europe/Moscow").tz_localize(None)
    return idx.to_numpy(dtype="datetime64[D]")


def _borrow_fractions(day_ids: np.ndarray, annual_rate: float) -> np.ndarray:
    days_passed = np.diff(day_ids, prepend=day_ids[0]).astype("timedelta64[D]").astype(float)
    return days_passed * annual_rate / 365.0


def _split_indices(
    day_ids: np.ndarray,
    *,
    holdout_frac: float,
    holdout_months: int | None = None,
    val_frac: float,
    window: int,
    episode: int,
) -> tuple[int, int]:
    if not 0 < val_frac < 1:
        raise ValueError("val_frac must be between 0 and 1")
    n = len(day_ids)
    if not n:
        raise ValueError("no aligned NoteTorch bars")
    if holdout_months is None:
        if not 0 < holdout_frac < 1:
            raise ValueError("holdout_frac must be between 0 and 1")
        test_idx = int(n * (1.0 - holdout_frac))
        if not 0 < test_idx < n:
            raise ValueError("holdout_frac leaves an empty NoteTorch split")
        cut_h = int(np.searchsorted(day_ids, day_ids[test_idx]))
    else:
        import pandas as pd

        if isinstance(holdout_months, bool) or not isinstance(holdout_months, int) or holdout_months < 1:
            raise ValueError("holdout_months must be a positive integer")
        cutoff = pd.Timestamp(day_ids[-1]) - pd.DateOffset(months=holdout_months)
        cut_h = int(np.searchsorted(day_ids, np.datetime64(cutoff.date(), "D")))
        test_idx = cut_h
        if not cut_h:
            raise ValueError(f"not enough history for a {holdout_months}-month NoteTorch holdout and training")
    val_idx = int(test_idx * (1.0 - val_frac))
    cut_v = int(np.searchsorted(day_ids, day_ids[val_idx]))
    if cut_v < window + episode + 3:
        raise ValueError("not enough NoteTorch training bars for one episode")
    holdout_warmup = 0 if holdout_months is not None else window
    for name, sessions in (
        ("validation", day_ids[cut_v + window:cut_h]),
        ("holdout", day_ids[cut_h + holdout_warmup:]),
    ):
        if len(np.unique(sessions)) < 2:
            raise ValueError(f"not enough NoteTorch {name} bars across trading sessions")
    return cut_v, cut_h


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
    open_prices: torch.Tensor | None = None,
    day_ids: np.ndarray | None = None,
    short_borrow_rate: float = 0.0,
    report_trailing_year: bool = False,
    validation_windows: int = 0,
    equity_path: Path | None = None,
    bar_times=None,
) -> dict:
    """Run the recurrent policy once per refresh and mark each intervening bar."""
    model.eval()
    T, N, _ = features.shape
    if not (1 <= window < T):
        raise ValueError("the NoteTorch evaluation window must fit before at least one fill")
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
    borrow = (
        torch.as_tensor(_borrow_fractions(day_ids, short_borrow_rate), device=device, dtype=prices.dtype)
        if day_ids is not None else None
    )
    while t < T - 1:
        curr_p = prices[t]
        end = min(t + sticky, T - 1)
        steps = end - t
        win = features[t - window + 1 : t + 1]
        mkt = win.permute(1, 0, 2).unsqueeze(0).unsqueeze(0)
        unreal = torch.where(
            pos != 0,
            pos * (curr_p - entry) / (entry + 1e-8),
            torch.zeros_like(curr_p),
        )
        port = torch.stack(
            [pos, unreal * 100.0, torch.clamp(time_in / 30.0, 0, 3), max_pnl * 100.0],
            dim=-1,
        ).unsqueeze(0).unsqueeze(0)
        with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
            actions, _, hidden = model.act_live(
                mkt, port, hidden, max_positions=max_slots,
                deterministic=True, conf_thresh=conf_thresh,
            )
        target = actions.squeeze(0).float() - 1.0
        active_bars += steps * int((target != 0).any().item())
        turnover = torch.abs(target - pos)
        n_trades += int((turnover > 0).sum().item())
        next_close = prices[t + 1 : end + 1]
        prior_close = prices[t:end]
        next_open = prior_close if open_prices is None else open_prices[t + 1 : end + 1]
        prior_position = torch.cat((pos.unsqueeze(0), target.expand(steps - 1, N)))
        pnl = next_open_pnl(
            prior_position, target.expand(steps, N), prior_close, next_open, next_close,
            cost=cost, slot_weight=slot_w, borrow=borrow[t + 1 : end + 1] if borrow is not None else 0.0,
        )
        equity.extend((equity[-1] * (1.0 + pnl.double()).cumprod(dim=0)).tolist())
        opened = (target != 0) & (target != pos)
        kept = (target != 0) & (target == pos)
        entry = torch.where(opened, next_open[0], entry)
        time_in = torch.where(
            opened,
            torch.full_like(time_in, steps),
            torch.where(kept, time_in + steps, torch.zeros_like(time_in)),
        )
        close_marks = torch.where(
            target != 0,
            target * (next_close - entry) / (entry + 1e-8),
            torch.zeros_like(next_close),
        )
        opened_peak = close_marks[1:].amax(dim=0).clamp(min=0.0) if steps > 1 else torch.zeros_like(max_pnl)
        max_pnl = torch.where(
            opened,
            opened_peak,
            torch.where(kept, torch.maximum(max_pnl, close_marks.amax(dim=0)), torch.zeros_like(max_pnl)),
        )
        pos = target
        t = end
    m = _summarize_equity(equity, None if day_ids is None else day_ids[window:])
    first_fill = prices[window - 1] if open_prices is None else open_prices[window]
    bh = prices[-1] / first_fill - 1.0
    m["buy_hold_eq_ret"] = float(bh.mean().item())
    m["n_trades"] = n_trades
    m["active_bar_frac"] = active_bars / max(1, m["n_bars"])
    m["final_equity"] = equity[-1]
    m["conf_thresh"] = conf_thresh
    m["sticky_every"] = sticky
    if validation_windows:
        if day_ids is None:
            raise ValueError("NoteTorch validation windows require session IDs")
        m["subwindows"] = _session_subwindows(equity, day_ids[window:], validation_windows)
    if report_trailing_year:
        from traider.eval.metrics import trailing_year_performance

        m["trailing_year"] = (
            trailing_year_performance(equity[1:], day_ids[window:], initial_capital=equity[0])
            if day_ids is not None else None
        )
    if equity_path is not None:
        import pandas as pd

        if bar_times is None or len(bar_times) != T:
            raise ValueError("one timestamp is required per NoteTorch evaluation bar")
        closes = pd.DatetimeIndex(bar_times[window - 1:]) + pd.Timedelta(minutes=10)
        if closes.tz is None:
            closes = closes.tz_localize("Europe/Moscow")
        seconds = closes.tz_convert("UTC").as_unit("s").asi8
        temp_path = equity_path.with_suffix(".tmp.parquet")
        pd.DataFrame({"time": seconds, "equity": equity}).to_parquet(temp_path, index=False)
        temp_path.replace(equity_path)
    return m


def _sharpe_bonus(
    sharpe: float, *, weight: float = 0.35, target_lo: float = SHARPE_TARGET[0]
) -> float:
    """Reward annualized Sharpe up to the target range."""
    s = float(sharpe)
    if s < 0:
        return weight * s
    core = min(s, target_lo) + 0.45 * max(0.0, min(s, SHARPE_TARGET[1]) - target_lo)
    under = -0.55 * max(0.0, target_lo - max(s, 0.0))
    return weight * (core + under)


def _score_edge(m: dict) -> tuple:
    """Stage-1: return + rising Sharpe; soft DD so we don't hand stage2 a blown book."""
    ret = float(m["ret"])
    sharpe = float(m["sharpe"])
    act = float(m.get("active_bar_frac") or 0)
    trades = float(m.get("n_trades") or 0)
    dd = abs(float(m.get("max_dd") or 0))
    churn_pen = -0.01 * max(0.0, trades / 8000.0)
    flat_pen = -1.5 if (abs(ret) < 1e-6 and act < 0.05) else 0.0
    dd_pen = -0.6 * max(0.0, dd - 0.25) - 1.2 * max(0.0, dd - 0.35)
    sh = _sharpe_bonus(sharpe, weight=0.18, target_lo=2.0)
    return (ret + flat_pen + churn_pen + dd_pen + sh, sharpe, min(act, 0.95))


def _score_safe(m: dict) -> tuple:
    """Stage-2: control drawdown while improving Sharpe."""
    ret = float(m["ret"])
    sharpe = float(m["sharpe"])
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
    sh = _sharpe_bonus(sharpe, weight=0.45)
    return (ret + dd_pen + churn_pen + flat_pen + sticky_pen + sh, sharpe, -dd)


def _score_validation(m: dict) -> tuple:
    """Select an active policy on validation using returns, drawdown and Sharpe."""
    ret = float(m["ret"])
    sharpe = float(m["sharpe"])
    act = float(m.get("active_bar_frac") or 0)
    dd = abs(float(m.get("max_dd") or 0))
    activity_penalty = 1.0 if act < MIN_ACTIVE_BAR_FRAC else 0.0
    if ret <= 0:
        return (False, ret - 3.0 * dd + 0.2 * sharpe - activity_penalty, sharpe, -dd)
    dd_pen = (
        -5.0 * max(0.0, dd - 0.12)
        - 8.0 * max(0.0, dd - 0.18)
        - 14.0 * max(0.0, dd - 0.25)
    )
    act_pen = -0.4 * max(0.0, act - 0.88)
    sh = _sharpe_bonus(sharpe, weight=0.7)
    eligible = (
        dd <= MAX_VALIDATION_DRAWDOWN
        and act >= MIN_ACTIVE_BAR_FRAC
        and int(m.get("n_trades") or 0) >= MIN_TRADES
    )
    return (eligible, ret + dd_pen + act_pen + sh - activity_penalty, sharpe, -dd)


def _score_robust_validation(metrics: dict, benchmark: list[dict]) -> tuple:
    windows = metrics["subwindows"]
    if len(windows) != len(benchmark):
        raise ValueError("NoteTorch policy and benchmark validation windows must align")
    returns = np.asarray([window["ret"] for window in windows])
    excess = returns - np.asarray([window["ret"] for window in benchmark])
    sharpes = [window["sharpe"] for window in windows]
    median_ret, median_excess = float(np.median(returns)), float(np.median(excess))
    eligible = bool(_score_validation(metrics)[0] and median_ret > 0 and median_excess > 0)
    stability = (
        0.5 * float(metrics["sharpe"]) + 0.5 * float(np.median(sharpes))
        + 0.25 * min(sharpes) + 2.0 * float(metrics["max_dd"])
    )
    return eligible, stability, median_excess, median_ret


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
    open_prices: torch.Tensor | None = None,
    day_ids: np.ndarray | None = None,
    short_borrow_rate: float = 0.0,
    validation_windows: int = 0,
) -> dict:
    """Oracle teacher policy (no net) — sanity check that labels can make money."""
    labels = _momentum_labels(features, mom_idx=mom_idx, max_slots=max_slots)
    T, N = prices.shape
    cost = fee_rate + slippage
    slot_w = 1.0 / max_slots
    sticky = max(1, sticky_every)
    offsets = torch.arange(T - window, device=device)
    target = labels[window - 1 + (offsets // sticky) * sticky].float() - 1.0
    positions = torch.cat((torch.zeros(1, N, device=device), target[:-1]))
    current_close = prices[window - 1 : -1]
    next_open = current_close if open_prices is None else open_prices[window:]
    borrow = (
        torch.as_tensor(_borrow_fractions(day_ids, short_borrow_rate)[window:], device=device, dtype=prices.dtype)
        if day_ids is not None else 0.0
    )
    pnl = next_open_pnl(
        positions, target, current_close, next_open, prices[window:],
        cost=cost, slot_weight=slot_w, borrow=borrow,
    )
    equity = [1.0, *((1.0 + pnl.double()).cumprod(dim=0)).tolist()]
    m = _summarize_equity(equity, None if day_ids is None else day_ids[window:])
    first_fill = prices[window - 1] if open_prices is None else open_prices[window]
    bh = prices[-1] / first_fill - 1.0
    m["buy_hold_eq_ret"] = float(bh.mean().item())
    m["n_trades"] = int((target != positions).sum().item())
    m["active_bar_frac"] = float((target != 0).any(dim=1).float().mean().item())
    m["kind"] = "teacher_rule"
    if validation_windows:
        if day_ids is None:
            raise ValueError("NoteTorch validation windows require session IDs")
        m["subwindows"] = _session_subwindows(equity, day_ids[window:], validation_windows)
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
    strength = torch.where(labels != 1, mom.abs(), -torch.inf)
    selected = torch.topk(strength, k=k, dim=1).indices
    in_slots = torch.zeros_like(labels, dtype=torch.bool).scatter_(1, selected, True)
    return torch.where(in_slots, labels, 1)


def _net_edge_labels(
    opens: torch.Tensor,
    session_ids: np.ndarray,
    *,
    horizons: tuple[int, ...],
    max_slots: int,
    trade_cost: float,
    short_borrow_rate: float,
    min_net_edge: float,
) -> torch.Tensor:
    """Label decisions using forward realizations entirely within the training partition."""
    limit = len(opens) - max(horizons) - 1
    if limit <= 0:
        raise ValueError("not enough training bars for the NoteTorch BC horizons")
    entry = opens[1 : limit + 1]
    longs = []
    shorts = []
    for bars in horizons:
        gross = opens[1 + bars : limit + 1 + bars] / entry - 1
        days = (session_ids[1 + bars : limit + 1 + bars] - session_ids[1 : limit + 1])
        borrow = torch.as_tensor(
            days.astype("timedelta64[D]").astype(float) * short_borrow_rate / 365,
            device=opens.device, dtype=opens.dtype,
        ).unsqueeze(1)
        longs.append(gross - 2 * trade_cost)
        shorts.append(-gross - 2 * trade_cost - borrow)

    def edge(pnls: list[torch.Tensor]) -> torch.Tensor:
        path = torch.stack(pnls)
        return path.mean(dim=0) - 0.35 * path.std(dim=0, correction=0)

    long_edge, short_edge = edge(longs), edge(shorts)
    strength = torch.maximum(long_edge, short_edge)
    slots = torch.topk(strength, k=min(max_slots, opens.size(1)), dim=1).indices
    in_slots = torch.zeros_like(strength, dtype=torch.bool).scatter_(1, slots, True)
    direction = torch.where(long_edge >= short_edge, 2, 0)
    return torch.where(in_slots & (strength > min_net_edge), direction, 1)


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
    labels: torch.Tensor | None = None,
    sequence_steps: int = 1,
    decision_stride: int = 1,
) -> float:
    """Warm start the policy using market windows and train-only targets."""
    del prices
    T, N, _ = features.shape
    if labels is None:
        labels = _momentum_labels(features, mom_idx=mom_idx, max_slots=max_slots)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    model.train()
    last = 0.0
    lo, hi = window - 1 + (sequence_steps - 1) * decision_stride, min(T - 1, len(labels))
    if lo >= hi:
        raise ValueError("not enough training bars for the NoteTorch BC input sequence")
    offsets = (
        torch.arange(1 - sequence_steps, 1, device=device)[:, None] * decision_stride
        + torch.arange(1 - window, 1, device=device)[None, :]
    )
    for ep in range(epochs):
        losses = []
        for _ in range(batches):
            ts = torch.randint(lo, hi, (64,), device=device)
            port = torch.zeros(64, sequence_steps, N, 4, device=device)
            y = labels[ts]
            mkt = features[ts[:, None, None] + offsets].permute(0, 1, 3, 2, 4)
            logits, _v, _h = model(mkt, port, None)
            loss = F.cross_entropy(logits[:, -1].reshape(-1, 3), y.reshape(-1))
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
    validation: tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray],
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
    decision_bars = int(cfg.get("ppo_decision_bars", 1))
    feats_val, prices_val, opens_val, val_days = validation

    best_val = None
    best_state = None
    best_conf = float(cfg.get("best_conf") or 0.05)
    hist: list = []

    use_amp = device.startswith("cuda") and bool(cfg.get("amp", True))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    print(
        f"[{stage_name}] PPO updates={updates} decision_bars={decision_bars} lr={lr} ent={ent0}→{ent1} amp={use_amp}",
        flush=True,
    )
    mkt, port = env.reset()
    hidden = None

    # PPO replays the sampled policy under the same network mode, including dropout.
    # Eval mode still allows gradients during the optimizer update below.
    model.eval()
    for upd in range(1, updates + 1):
        warm_u = max(1, int(updates * fee_warm_frac))
        fee_scale = 0.25 + 0.75 * min(1.0, upd / warm_u)
        env.set_fee_scale(fee_scale)
        ent_coef = ent0 + (ent1 - ent0) * min(1.0, upd / max(1, updates))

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
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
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
                (mkt2, port2), reward, done = env.step_held(actions, decision_bars)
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
        done_by_step = dones.bool()
        reset_steps = set((done_by_step[:-1].any(dim=1).nonzero().flatten() + 1).tolist())
        chunk_edges = sorted({*range(0, Tlen, chunk), *reset_steps, Tlen})
        del rewards, values, dones, advantages, returns
        _cuda_cleanup()

        loss_acc = []
        try:
            for _epoch in range(ppo_epochs):
                hidden_mb = h0_dev
                for start, end in zip(chunk_edges, chunk_edges[1:]):
                    if start in reset_steps:
                        keep = (~done_by_step[start - 1]).to(device).repeat_interleave(N)
                        hidden_mb = hidden_mb * keep.view(1, B * N, 1)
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
            for th in ths:
                try:
                    vm = evaluate_walk(
                        model,
                        feats_val,
                        prices_val,
                        window=W,
                        fee_rate=fee_rate,
                        slippage=slippage,
                        max_slots=max_slots,
                        device=device,
                        conf_thresh=th,
                        sticky_every=sticky,
                        open_prices=opens_val,
                        day_ids=val_days,
                        short_borrow_rate=float(cfg["short_borrow_rate"]),
                        validation_windows=int(cfg.get("robust_validation_windows", 0)),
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

    data_dir = Path(cfg.get("data_dir") or os.environ.get("DATA_DIR", "data"))
    tickers = [str(t).strip().upper() for t in cfg["tickers"]]
    if len(tickers) < 2 or not all(tickers) or len(tickers) != len(set(tickers)):
        raise ValueError("NoteTorch requires at least two unique tickers")
    X, P, O, times, ok = build_execution_panel(data_dir, tickers)
    print(f"panel T={len(times)} N={len(ok)} F={X.shape[-1]} device={device} {ok}", flush=True)

    holdout_months = cfg.get("holdout_months")
    holdout_frac = float(cfg.get("holdout_frac", 0.20)) if holdout_months is None else 0.20
    val_frac = float(cfg.get("val_frac", 0.1))
    W = int(cfg["window_size"])
    decision_bars = cfg.get("ppo_decision_bars", 1)
    if isinstance(decision_bars, bool) or not isinstance(decision_bars, int) or decision_bars < 1:
        raise ValueError("ppo_decision_bars must be a positive integer")
    robust_windows = cfg.get("robust_validation_windows", 0)
    if type(robust_windows) is not int or robust_windows not in {0, 2, 3, 4, 5, 6}:
        raise ValueError("robust_validation_windows must be zero or an integer from two to six")
    episode_bars = int(cfg["ep_len"])
    if decision_bars > 1:
        episode_bars = max(4, math.ceil(episode_bars / decision_bars)) * decision_bars
    day_ids = _session_ids(times)
    cut_v, cut_h = _split_indices(
        day_ids, holdout_frac=holdout_frac, holdout_months=holdout_months,
        val_frac=val_frac, window=W, episode=episode_bars,
    )
    train_bars, val_bars, holdout_bars = cut_v, cut_h - cut_v, len(times) - cut_h
    print(
        f"train={train_bars} val={val_bars} holdout={holdout_bars} "
        f"val_cut={times[cut_v]} ho_cut={times[cut_h]}",
        flush=True,
    )

    def panel(start: int, end: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
        return (
            torch.as_tensor(X[start:end], dtype=torch.float32, device=device),
            torch.as_tensor(P[start:end], dtype=torch.float32, device=device),
            torch.as_tensor(O[start:end], dtype=torch.float32, device=device),
            day_ids[start:end],
        )

    feats_tr, prices_tr, opens_tr, train_days = panel(0, cut_v)
    validation = panel(cut_v, cut_h)
    feats_va, prices_va, opens_va, val_days = validation

    N = feats_tr.shape[1]
    Fdim = feats_tr.shape[2]
    fee_rate = float(cfg["fee_rate"])
    slippage = float(cfg["slippage"])
    short_borrow_rate = float(cfg.get("short_borrow_rate", 0.10))
    for name, rate in (
        ("fee_rate", fee_rate), ("slippage", slippage), ("short_borrow_rate", short_borrow_rate)
    ):
        if not (0 <= rate <= 1):
            raise ValueError(f"{name} must be between 0 and 1")
    cfg["short_borrow_rate"] = short_borrow_rate
    # Variable universe: slots scale with N but stay concentrated
    max_slots = max(1, min(int(cfg.get("max_slots") or 3), N))
    print(f"universe N={N} max_slots={max_slots}", flush=True)

    model = MultiAssetTradingNet(
        num_assets=N, mkt_features=Fdim, window_size=W
    ).to(device)

    sticky = decision_bars if decision_bars > 1 else int(cfg.get("sticky_every") or 54)
    mom_idx = int(cfg.get("mom_feat_idx") or 7)
    print("[0/4] teacher rule baseline (validation)", flush=True)
    teacher_val = evaluate_teacher_rule(
        feats_va,
        prices_va,
        mom_idx=mom_idx,
        max_slots=max_slots,
        window=W,
        fee_rate=fee_rate,
        slippage=slippage,
        sticky_every=sticky,
        device=device,
        open_prices=opens_va,
        day_ids=val_days,
        short_borrow_rate=short_borrow_rate,
        validation_windows=robust_windows,
    )
    rank_validation = (
        partial(_score_robust_validation, benchmark=teacher_val["subwindows"])
        if robust_windows else _score_validation
    )
    rank_stage1 = rank_validation if robust_windows else _score_edge
    rank_stage2 = rank_validation if robust_windows else _score_safe
    print(
        f"  teacher val ret={teacher_val['ret']:.4f} sharpe={teacher_val['sharpe']:.2f} "
        f"tr={teacher_val['n_trades']}",
        flush=True,
    )

    bc_target = str(cfg.get("bc_target") or "momentum")
    bc_horizons: tuple[int, ...] = ()
    labels = None
    if bc_target == "net_edge":
        requested_horizons = cfg.get("bc_horizons", (max(1, sticky // 2), sticky, 2 * sticky))
        if not isinstance(requested_horizons, (list, tuple)) or not requested_horizons or any(
            isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in requested_horizons
        ):
            raise ValueError("bc_horizons must contain positive integers")
        bc_horizons = tuple(sorted(set(requested_horizons)))
        min_edge = float(cfg.get("bc_min_net_edge", 0.0004))
        if not (0 <= min_edge <= 1):
            raise ValueError("bc_min_net_edge must be between 0 and 1")
        labels = _net_edge_labels(
            opens_tr, train_days, horizons=bc_horizons, max_slots=max_slots,
            trade_cost=fee_rate + slippage, short_borrow_rate=short_borrow_rate, min_net_edge=min_edge,
        )
    elif bc_target != "momentum":
        raise ValueError("bc_target must be either net_edge or momentum")

    print(f"[1/4] BC pretrain target={bc_target} horizons={bc_horizons}", flush=True)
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
        labels=labels,
        sequence_steps=3 if bc_target == "net_edge" else 1,
        decision_stride=sticky,
    )
    _cuda_cleanup()

    best_sticky = int(sticky)
    best_val = None
    best_conf = 0.05
    selected_checkpoint = "behavior_cloning"
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for th in (0.02, 0.05, 0.08, 0.12, 0.2):
        vm = evaluate_walk(
            model,
            feats_va,
            prices_va,
            window=W,
            fee_rate=fee_rate,
            slippage=slippage,
            max_slots=max_slots,
            device=device,
            conf_thresh=th,
            sticky_every=best_sticky,
            open_prices=opens_va,
            day_ids=val_days,
            short_borrow_rate=short_borrow_rate,
            validation_windows=robust_windows,
        )
        print(
            f"  BC-val th={th} ret={vm['ret']:.4f} sharpe={vm['sharpe']:.2f} "
            f"dd={vm['max_dd']:.3f} tr={vm['n_trades']}",
            flush=True,
        )
        if best_val is None or rank_stage1(vm) > rank_stage1(best_val):
            best_val, best_conf = dict(vm), th
    shortlisted = {"behavior_cloning": (best_state, best_conf)} if robust_windows else {}

    stage1 = dict(cfg.get("stage1") or {})
    stage2 = dict(cfg.get("stage2") or {})
    art = Path(cfg.get("out_dir") or (Path(os.environ.get("CHECKPOINT_DIR", "checkpoints")) / "note_torch_research"))
    art.mkdir(parents=True, exist_ok=True)

    # --- Stage 1: squeeze max edge (trade hard) ---
    env = VectorizedMoexEnv(
        feats_tr,
        prices_tr,
        num_envs=int(cfg["num_envs"]),
        window_size=W,
        ep_len=episode_bars,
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
        open_prices=opens_tr,
        borrow_fractions=torch.as_tensor(
            _borrow_fractions(train_days, short_borrow_rate), dtype=torch.float32, device=device
        ),
    )
    u1 = int(stage1.get("total_updates", cfg.get("total_updates") or 40))
    s1_val, s1_conf, _, hist1 = _run_ppo_stage(
        model=model,
        env=env,
        validation=validation,
        cfg=cfg,
        device=device,
        N=N,
        max_slots=max_slots,
        fee_rate=fee_rate,
        slippage=slippage,
        sticky=best_sticky,
        score_fn=rank_stage1,
        stage_name="stage1-edge",
        updates=u1,
        lr=float(stage1.get("lr", cfg.get("lr") or 2.5e-4)),
        ent0=float(stage1.get("ent_coef", 0.04)),
        ent1=float(stage1.get("ent_coef_end", 0.012)),
        init_state=best_state,
        fee_warm_frac=float(stage1.get("fee_warmup_frac", 0.35)),
    )
    if robust_windows and s1_val is not None:
        shortlisted["ppo_stage1"] = ({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, s1_conf)
    if s1_val is not None and rank_stage1(s1_val) >= rank_stage1(best_val):
        best_val, best_conf = s1_val, s1_conf
        selected_checkpoint = "ppo_stage1"
    else:
        model.load_state_dict(best_state)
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
        validation=validation,
        cfg=cfg,
        device=device,
        N=N,
        max_slots=max_slots,
        fee_rate=fee_rate,
        slippage=slippage,
        sticky=best_sticky,
        score_fn=rank_stage2,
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
        take_s2 = rank_stage2(s2_val) >= rank_stage2(s1_ref)
        if not robust_windows and not take_s2 and s2_ret > 0 and s2_dd + 0.02 < s1_dd:
            take_s2 = True
            print(
                f"  stage2 wins on DD cut ({s1_dd:.3f}→{s2_dd:.3f}) despite score",
                flush=True,
            )
        s2_hist = [h for h in hist2 if h.get("stage") == "stage2-safe"]
        if s2_hist and float(s2_hist[-1].get("loss") or 0) > 40:
            take_s2 = False
            print("  ! stage2 loss unstable — keeping stage1 weights", flush=True)
        elif robust_windows:
            shortlisted["ppo_stage2"] = (
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, s2_conf,
            )
        if take_s2:
            best_val, best_conf = s2_val, s2_conf
            selected_checkpoint = "ppo_stage2"
        else:
            print("  ! stage2 did not beat stage1 on safe-score — keeping stage1 weights", flush=True)
            model.load_state_dict(stage1_state)
            best_val = s1_ref
    else:
        model.load_state_dict(stage1_state)

    print("[4/4] select execution settings on validation, then evaluate fixed holdout", flush=True)
    del env, feats_tr, prices_tr, opens_tr
    _cuda_cleanup()
    sticky_grid = [sticky] if decision_bars > 1 else sorted(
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
    finalists = shortlisted or {selected_checkpoint: (None, best_conf)}
    for checkpoint, (state, threshold) in finalists.items():
        if state is not None:
            model.load_state_dict(state)
        conf_grid = sorted({threshold, 0.08, 0.12, 0.18, 0.25, 0.32, 0.40})
        for st in sticky_grid:
            for th in conf_grid:
                vm = evaluate_walk(
                    model,
                    feats_va,
                    prices_va,
                    window=W,
                    fee_rate=fee_rate,
                    slippage=slippage,
                    max_slots=max_slots,
                    device=device,
                    conf_thresh=th,
                    sticky_every=st,
                    open_prices=opens_va,
                    day_ids=val_days,
                    short_borrow_rate=short_borrow_rate,
                    validation_windows=robust_windows,
                )
                alts.append((checkpoint, vm))
                print(
                    f"  VAL {checkpoint} th={th} st={st} ret={vm['ret']:.4f} "
                    f"sharpe={vm['sharpe']:.2f} dd={vm['max_dd']:.3f} "
                    f"act={vm['active_bar_frac']:.2f} tr={vm['n_trades']}",
                    flush=True,
                )
            _cuda_cleanup()
    selected_checkpoint, best_val = max(alts, key=lambda item: rank_validation(item[1]))
    if robust_windows:
        model.load_state_dict(finalists[selected_checkpoint][0])
    best_conf = float(best_val["conf_thresh"])
    best_sticky = int(best_val["sticky_every"])
    del validation, feats_va, prices_va, opens_va
    _cuda_cleanup()
    # A calendar holdout can use preceding observations for its first decision.
    # Its equity is still initialized to cash and its first fill is at cut_h.
    holdout_start = cut_h - W if holdout_months is not None else cut_h
    feats_ho, prices_ho, opens_ho, holdout_days = panel(holdout_start, len(times))
    holdout = evaluate_walk(
        model, feats_ho, prices_ho, window=W, fee_rate=fee_rate, slippage=slippage,
        max_slots=max_slots, device=device, conf_thresh=best_conf, sticky_every=best_sticky,
        open_prices=opens_ho, day_ids=holdout_days,
        short_borrow_rate=short_borrow_rate, report_trailing_year=True,
        equity_path=art / "holdout_equity.parquet", bar_times=times[holdout_start:],
    )
    teacher_ho = evaluate_teacher_rule(
        feats_ho, prices_ho, mom_idx=mom_idx, max_slots=max_slots, window=W,
        fee_rate=fee_rate, slippage=slippage, sticky_every=sticky, device=device,
        open_prices=opens_ho, day_ids=holdout_days,
        short_borrow_rate=short_borrow_rate,
    )
    print(
        f"  holdout conf={best_conf} sticky={best_sticky} "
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
    target_reached = sh >= SHARPE_TARGET[0]
    if target_reached:
        diagnosis.append("sharpe_at_least_5")
    elif sh >= 1.5:
        diagnosis.append("ok_mid_sharpe")
    elif float(holdout.get("ret") or 0) > 0 and sh < 1.0:
        diagnosis.append("low_sharpe")

    protocol = {
        "checkpoint_selection": "chronological_validation",
        "policy_settings_selection": "chronological_validation",
        "policy_holdout_evaluations": 1,
        "execution": "next_open",
        "sharpe_frequency": "daily",
        "sharpe_periods_per_year": 252,
        "sharpe_risk_free_rate": 0.0,
        "sharpe_target": list(SHARPE_TARGET),
        "short_borrow_rate": short_borrow_rate,
        "ppo_decision_bars": decision_bars,
        "ppo_episode_bars": episode_bars,
        "validation_windows": robust_windows,
        "validation_objective": "robust_benchmark_relative" if robust_windows else "full_window",
        "eligibility": {
            "return_min_exclusive": 0.0,
            "max_drawdown_abs": MAX_VALIDATION_DRAWDOWN,
            "min_active_bar_frac": MIN_ACTIVE_BAR_FRAC,
            "min_trades": MIN_TRADES,
        },
    }
    validation_eligible = bool(rank_validation(best_val)[0])
    if robust_windows:
        _, stability, median_excess, median_return = rank_validation(best_val)
        best_val["robust_validation"] = {
            "stability_score": stability,
            "median_excess_return": median_excess,
            "median_return": median_return,
        }
    holdout_eligible = bool(_score_validation(holdout)[0])
    acceptable = validation_eligible and holdout_eligible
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
            "selected_checkpoint": selected_checkpoint,
            "max_slots": max_slots,
            "holdout": holdout,
            "diagnosis": diagnosis,
            "evaluation_protocol": protocol,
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
            "selected_checkpoint": selected_checkpoint,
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
        "holdout_months": holdout_months,
        "updates_stage1": u1,
        "updates_stage2": u2,
        "best_val": best_val,
        "best_conf": best_conf,
        "best_sticky": best_sticky,
        "selected_checkpoint": selected_checkpoint,
        "bc_target": bc_target,
        "bc_horizons": list(bc_horizons),
        "teacher_val": teacher_val,
        "teacher_holdout": teacher_ho,
        "holdout": holdout,
        "holdout_equity_file": "holdout_equity.parquet",
        "validation_eligible": validation_eligible,
        "holdout_eligible": holdout_eligible,
        "acceptable": acceptable,
        "sharpe_target_reached": target_reached,
        "evaluation_protocol": protocol,
        "validation_candidates": len(alts),
        "diagnosis": diagnosis,
        "history_tail": (hist1 + hist2)[-8:],
        "ckpt": str(ckpt.name),
        "fee_rate": fee_rate,
        "slippage": slippage,
        "trained_at": _utc(),
        "stack": "note arch BC→RPPO edge→safe (variable N)",
    }
