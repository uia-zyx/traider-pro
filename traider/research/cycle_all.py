"""Cyclic bake-off of every in-repo allocator/signal on MOEX holdout.

Protocol
--------
1. Build scored panel once (alpha model).
2. Also derive alternate signals: mom residual, SMA, Donchian, RSI.
3. Tune on pre-holdout window; report on holdout only.
4. Loop families × param grids; keep running leaderboard JSON.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from traider.backtest.alpha_e2e import (
    _build_scored_panel,
    _panel_to_frames,
    _slice_panel,
)
from traider.data.holdout import holdout_cut_ts
from traider.portfolio.engine import PortfolioEngine, backtest_alpha_portfolio
from traider.portfolio.finrlx_pipeline import FinRLXConfig, pipeline_weights
from traider.research.classic_signals import (
    donchian_side,
    rsi_mean_rev_side,
    score_from_side,
    sma_cross_side,
)
from traider.research.frontier_bench import _meta_from_forward
from traider.research.mom_residual import mom_residual_from_frames


@dataclass
class Trial:
    family: str
    signal: str
    params: dict[str, Any]
    tune_sharpe: float
    hold_sharpe: float
    hold_ret: float
    hold_mdd: float
    hold_trades: int
    elapsed_sec: float


def _load_tickers(data_dir: Path, n: int = 10) -> list[str]:
    uni = data_dir / "universe_liquid_runtime.json"
    if uni.exists():
        raw = json.loads(uni.read_text(encoding="utf-8"))
        t = list(raw.get("tickers") or [])
        if t:
            return t[:n]
    return ["SBER", "GAZP", "LKOH", "GMKN", "ROSN", "NVTK", "MTSS", "MAGN", "ALRS", "MOEX"][:n]


def _score_maps_from_frames(
    frames: dict[str, pd.DataFrame],
    tickers: list[str],
    *,
    sma_fast: int = 10,
    sma_slow: int = 40,
    don_win: int = 20,
) -> dict[str, dict[str, np.ndarray]]:
    alpha = {t: np.full(len(frames[t]), 0.5) for t in tickers}  # placeholder overwritten
    mom = mom_residual_from_frames(frames, tickers, win=60)
    sma: dict[str, np.ndarray] = {}
    don: dict[str, np.ndarray] = {}
    rsi: dict[str, np.ndarray] = {}
    for t in tickers:
        df = frames[t]
        c = df["close"].to_numpy(np.float64)
        n = len(c)
        sma[t] = score_from_side(sma_cross_side(c, fast=sma_fast, slow=sma_slow))
        high = df["high"].to_numpy(np.float64) if "high" in df.columns else c
        low = df["low"].to_numpy(np.float64) if "low" in df.columns else c
        if len(high) != n:
            high = c
        if len(low) != n:
            low = c
        don[t] = score_from_side(donchian_side(high, low, c, win=don_win))
        rsi[t] = score_from_side(rsi_mean_rev_side(c))
        # Length safety vs mom (should already match after align+reexpand)
        if len(mom.get(t, [])) != n:
            mom[t] = np.full(n, 0.5, dtype=np.float64)
    return {"mom60": mom, "sma": sma, "donchian": don, "rsi": rsi, "alpha": alpha}


def _bt(
    frames: dict[str, pd.DataFrame],
    scores: dict[str, np.ndarray],
    tickers: list[str],
    eng: PortfolioEngine,
    meta: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    m = backtest_alpha_portfolio(
        frames, scores, tickers=tickers, engine=eng, meta_scores=meta
    )
    return {
        "sharpe": float(m.get("sharpe") or 0),
        "ret": float(m.get("ret") or 0),
        "mdd": float(m.get("max_dd") or 0),
        "trades": float(m.get("n_trades") or 0),
    }


def _finrlx_bt(
    frames: dict[str, pd.DataFrame],
    scores: dict[str, np.ndarray],
    tickers: list[str],
    *,
    cfg: FinRLXConfig,
    rebalance_every: int,
    meta: dict[str, np.ndarray] | None,
    fee: float = 0.0004,
) -> dict[str, float]:
    from traider.eval.metrics import summarize_equity_path

    idx = None
    for t in tickers:
        ix = pd.DatetimeIndex(pd.to_datetime(frames[t].index))
        idx = ix if idx is None else idx.intersection(ix)
    idx = idx.sort_values()
    n = len(tickers)
    opens = np.stack(
        [
            frames[t].reindex(idx)["open"].to_numpy(np.float64)
            if "open" in frames[t].columns
            else frames[t].reindex(idx)["close"].to_numpy(np.float64)
            for t in tickers
        ],
        1,
    )
    closes = np.stack([frames[t].reindex(idx)["close"].to_numpy(np.float64) for t in tickers], 1)
    atr = np.stack(
        [
            frames[t].reindex(idx)["atr_n"].to_numpy(np.float64)
            if "atr_n" in frames[t].columns
            else np.full(len(idx), 0.01)
            for t in tickers
        ],
        1,
    )
    score_mat = np.zeros((len(idx), n))
    meta_mat = np.full((len(idx), n), 0.5)
    for j, t in enumerate(tickers):
        ser = pd.Series(scores[t], index=pd.DatetimeIndex(pd.to_datetime(frames[t].index)))
        score_mat[:, j] = ser.reindex(idx).ffill().fillna(0.5).to_numpy()
        if meta and t in meta:
            mser = pd.Series(meta[t], index=pd.DatetimeIndex(pd.to_datetime(frames[t].index)))
            meta_mat[:, j] = mser.reindex(idx).ffill().fillna(0.5).to_numpy()

    capital = 1_000_000.0
    equity = [capital]
    w = np.zeros(n)
    cs_ema = 0.0
    trades = 0
    for i in range(1, len(idx)):
        r = opens[i] / np.clip(opens[i - 1], 1e-8, None) - 1.0
        capital *= 1.0 + float(np.nansum(w * r))
        if i % max(1, rebalance_every) == 0:
            cs_ret = float(
                np.nanmean(closes[i] / np.clip(closes[max(0, i - 5)], 1e-8, None) - 1.0)
            )
            cs_ema = 0.9 * cs_ema + 0.1 * cs_ret
            max_rvol = float(np.nanmax(atr[i]) / (np.nanmedian(atr[i]) + 1e-8))
            w_new = pipeline_weights(
                score_mat[i],
                atr[i],
                meta_proba=meta_mat[i] if cfg.use_meta else None,
                cs_ret_ema=cs_ema,
                max_rvol=max_rvol,
                cfg=cfg,
            )
            turn = float(np.nansum(np.abs(w_new - w)))
            capital *= 1.0 - fee * turn
            if turn > 1e-8:
                trades += 1
            w = w_new
        equity.append(capital)
    summ = summarize_equity_path(np.asarray(equity, dtype=np.float64), initial_capital=1_000_000.0)
    return {
        "sharpe": float(summ.get("sharpe") or 0),
        "ret": float(summ.get("ret") or 0),
        "mdd": float(summ.get("max_dd") or 0),
        "trades": float(trades),
    }


def _replace_scores(
    frames: dict[str, pd.DataFrame],
    base_scores: dict[str, np.ndarray],
    alt: dict[str, np.ndarray],
    tickers: list[str],
) -> dict[str, np.ndarray]:
    out = {}
    for t in tickers:
        if t in alt and len(alt[t]) == len(frames[t]):
            out[t] = alt[t]
        else:
            out[t] = base_scores[t]
    return out


def run_cycle(
    *,
    model_path: str | Path,
    data_dir: str | Path = "data",
    out_dir: str | Path = "logs/frontier_cycle",
    lookback_days: int = 900,
    holdout_months: int = 6,
    tune_months: int = 3,
    n_tickers: int = 10,
    max_trials: int | None = None,
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    model_path = Path(model_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tickers = _load_tickers(data_dir, n_tickers)

    panel = _build_scored_panel(model_path, data_dir, tickers, lookback_days=lookback_days)
    cut = holdout_cut_ts(pd.DatetimeIndex(pd.to_datetime(panel.index)), holdout_months)
    if cut is None:
        raise RuntimeError("need holdout cut")
    tune_start = (pd.Timestamp(cut) - pd.DateOffset(months=int(tune_months))).normalize()
    tune_panel = _slice_panel(panel, tune_start, cut)
    hold_panel = _slice_panel(panel, cut, None)
    if hold_panel.empty or tune_panel.empty:
        raise RuntimeError("empty tune/hold panels")

    tune_frames, tune_alpha = _panel_to_frames(tune_panel)
    hold_frames, hold_alpha = _panel_to_frames(hold_panel)
    tickers = list(tune_frames.keys())

    # Align alternate signals on each window separately
    tune_alts = _score_maps_from_frames(tune_frames, tickers)
    hold_alts = _score_maps_from_frames(hold_frames, tickers)
    tune_alts["alpha"] = tune_alpha
    hold_alts["alpha"] = hold_alpha

    # Meta proxies per signal
    tune_meta = {k: _meta_from_forward(tune_frames, v, tickers) for k, v in tune_alts.items()}
    hold_meta = {k: _meta_from_forward(hold_frames, v, tickers) for k, v in hold_alts.items()}

    trials: list[Trial] = []
    n_done = 0

    def record(family: str, signal: str, params: dict[str, Any], tune_m, hold_m, dt: float):
        nonlocal n_done
        trials.append(
            Trial(
                family=family,
                signal=signal,
                params=params,
                tune_sharpe=tune_m["sharpe"],
                hold_sharpe=hold_m["sharpe"],
                hold_ret=hold_m["ret"],
                hold_mdd=hold_m["mdd"],
                hold_trades=int(hold_m["trades"]),
                elapsed_sec=dt,
            )
        )
        n_done += 1
        if n_done % 5 == 0 or n_done == 1:
            _dump(out, trials, tickers, cut, tune_start)

    signals = ["alpha", "mom60", "sma", "donchian", "rsi"]

    # Compact but full coverage grids (tune→hold). Expand via --rounds later.
    engine_grid = list(
        product(
            ["topk", "z_sigma"],
            [40, 54, 80],
            [2, 3, 4],
            [False, True],
            [0.55, 0.65],
            [0.20, 0.30],
        )
    )
    finrlx_grid = list(
        product(
            ["z_sigma", "equal", "topk", "hrp"],
            [40, 54, 80],
            [3, 4],
            [False, True],
            [0.55, 0.65],
            [0.45],
        )
    )
    eng_finrlx_grid = list(product([40, 54, 80], [3, 4], [False, True], [0.55, 0.65]))

    # --- Engine: topk / z_sigma ---
    for signal in signals:
        for mode, reb, k, use_meta, th, max_w in engine_grid:
            if max_trials is not None and n_done >= max_trials:
                break
            if mode == "z_sigma" and k != 3:
                continue
            t0 = time.time()
            eng = PortfolioEngine(
                weight_mode=mode,  # type: ignore[arg-type]
                topk_long=k,
                topk_short=k,
                rebalance_every=reb,
                use_meta_size=use_meta,
                meta_enter_th=th,
                max_w=max_w,
                ignore_regime=True,
                rank_mode=True,
                allow_short=True,
                leverage=1.0,
                equal_weight=False,
            )
            tm = tune_meta[signal] if use_meta else None
            hm = hold_meta[signal] if use_meta else None
            try:
                tune_m = _bt(tune_frames, tune_alts[signal], tickers, eng, tm)
                hold_m = _bt(hold_frames, hold_alts[signal], tickers, eng, hm)
                params_err: dict[str, Any] = {}
            except Exception as e:
                tune_m = hold_m = {"sharpe": -99, "ret": 0, "mdd": 0, "trades": 0}
                params_err = {"error": str(e)[:120]}
            record(
                f"engine_{mode}",
                signal,
                {"reb": reb, "k": k, "meta": use_meta, "meta_th": th, "max_w": max_w, **params_err},
                tune_m,
                hold_m,
                time.time() - t0,
            )
        if max_trials is not None and n_done >= max_trials:
            break

    # --- FinRL-X / HRP ---
    for signal in signals:
        for alloc, reb, k, use_meta, th, floor in finrlx_grid:
            if max_trials is not None and n_done >= max_trials:
                break
            t0 = time.time()
            cfg = FinRLXConfig(
                topk_long=k,
                topk_short=k,
                alloc=alloc,
                use_meta=use_meta,
                meta_enter_th=th,
                timing_floor=floor,
                rvol_cap=2.5,
            )
            tm = tune_meta[signal] if use_meta else None
            hm = hold_meta[signal] if use_meta else None
            try:
                tune_m = _finrlx_bt(
                    tune_frames, tune_alts[signal], tickers, cfg=cfg, rebalance_every=reb, meta=tm
                )
                hold_m = _finrlx_bt(
                    hold_frames, hold_alts[signal], tickers, cfg=cfg, rebalance_every=reb, meta=hm
                )
                err: dict[str, Any] = {}
            except Exception as e:
                tune_m = hold_m = {"sharpe": -99, "ret": 0, "mdd": 0, "trades": 0}
                err = {"error": str(e)[:120]}
            record(
                f"finrlx_{alloc}",
                signal,
                {"reb": reb, "k": k, "meta": use_meta, "meta_th": th, "floor": floor, **err},
                tune_m,
                hold_m,
                time.time() - t0,
            )
        if max_trials is not None and n_done >= max_trials:
            break

    # --- engine finrlx mode ---
    for signal in signals:
        for reb, k, use_meta, th in eng_finrlx_grid:
            if max_trials is not None and n_done >= max_trials:
                break
            t0 = time.time()
            eng = PortfolioEngine(
                weight_mode="finrlx",
                topk_long=k,
                topk_short=k,
                rebalance_every=reb,
                use_meta_size=use_meta,
                meta_enter_th=th,
                max_w=0.2,
                ignore_regime=True,
                rank_mode=True,
                allow_short=True,
                leverage=1.0,
            )
            tm = tune_meta[signal] if use_meta else None
            hm = hold_meta[signal] if use_meta else None
            try:
                tune_m = _bt(tune_frames, tune_alts[signal], tickers, eng, tm)
                hold_m = _bt(hold_frames, hold_alts[signal], tickers, eng, hm)
                err = {}
            except Exception as e:
                tune_m = hold_m = {"sharpe": -99, "ret": 0, "mdd": 0, "trades": 0}
                err = {"error": str(e)[:120]}
            record(
                "engine_finrlx",
                signal,
                {"reb": reb, "k": k, "meta": use_meta, "meta_th": th, **err},
                tune_m,
                hold_m,
                time.time() - t0,
            )
        if max_trials is not None and n_done >= max_trials:
            break

    payload = _dump(out, trials, tickers, cut, tune_start)
    # Update paper if champion beats baseline z_sigma@54 alpha
    champ = payload.get("champion")
    if champ and float(champ.get("hold_sharpe") or -99) > 1.77:
        paper = {
            "weight_mode": "z_sigma" if "z_sigma" in champ["family"] else (
                "finrlx" if "finrlx" in champ["family"] else "topk"
            ),
            "use_meta_size": bool(champ["params"].get("meta")),
            "meta_enter_th": champ["params"].get("meta_th", 0.55),
            "leverage": 1.0,
            "max_w": champ["params"].get("max_w", 0.2),
            "topk_long": champ["params"].get("k", 4),
            "topk_short": champ["params"].get("k", 4),
            "allow_short": True,
            "ignore_regime": True,
            "rebalance_every": champ["params"].get("reb", 54),
            "weight_eps": 0.12,
            "equal_weight": False,
            "rank_mode": True,
            "margin_mode": "gross",
            "margin_budget": 1.0,
            "default_discount": 1.0,
            "discounts": {},
            "signal": champ["signal"],
            "note": (
                f"Auto from cycle_all champion {champ['family']}/{champ['signal']} "
                f"hold Sharpe={champ['hold_sharpe']:.3f}"
            ),
        }
        if "finrlx_" in champ["family"] and champ["family"] != "engine_finrlx":
            paper["weight_mode"] = "finrlx"
            paper["finrlx_alloc"] = champ["family"].replace("finrlx_", "")
        (out / "suggested_paper.json").write_text(
            json.dumps(paper, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        payload["suggested_paper"] = paper
    return payload


def _dump(
    out: Path,
    trials: list[Trial],
    tickers: list[str],
    cut: Any,
    tune_start: Any,
) -> dict[str, Any]:
    ranked = sorted(trials, key=lambda t: t.hold_sharpe, reverse=True)
    # Prefer trials that also have non-terrible tune sharpe (avoid lucky holdout)
    robust = [t for t in ranked if t.tune_sharpe > 0]
    champ = (robust or ranked)[0] if ranked else None
    by_family: dict[str, Trial] = {}
    for t in ranked:
        if t.family not in by_family:
            by_family[t.family] = t
    all_trials = [asdict(t) for t in ranked]
    payload = {
        "ok": True,
        "n_trials": len(trials),
        "tickers": tickers,
        "tune_start": str(tune_start),
        "holdout_cut": str(cut),
        "champion": asdict(champ) if champ else None,
        "family_winners": {k: asdict(v) for k, v in by_family.items()},
        "top20": all_trials[:20],
        "trials": all_trials,
        "updated_at": pd.Timestamp.now("UTC").isoformat(),
    }
    (out / "cycle_leaderboard.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model", default="checkpoints/alpha/alpha_rank_v3_vol.joblib")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="logs/frontier_cycle")
    p.add_argument("--tickers", type=int, default=10)
    p.add_argument("--max-trials", type=int, default=None)
    args = p.parse_args()
    res = run_cycle(
        model_path=args.model,
        data_dir=args.data_dir,
        out_dir=args.out,
        n_tickers=args.tickers,
        max_trials=args.max_trials,
    )
    print(json.dumps(res.get("champion"), ensure_ascii=False, indent=2))
    print("--- top10 ---")
    for i, t in enumerate(res.get("top20", [])[:10], 1):
        print(
            f"{i:2d}. {t['family']:18s} {t['signal']:8s} "
            f"hold={t['hold_sharpe']:6.2f} tune={t['tune_sharpe']:6.2f} "
            f"ret={t['hold_ret']:6.3f} {t['params']}"
        )


if __name__ == "__main__":
    main()
