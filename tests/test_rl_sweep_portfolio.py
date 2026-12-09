"""Val-only sleeve selection / weighting for the RL sweep portfolio."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("stable_baselines3")

from traider.rl.features import DEFAULT_TOP10, DEFAULT_TOP30  # noqa: E402
from traider.rl.sweep import (  # noqa: E402
    build_portfolio,
    passes_val_filter,
    select_sleeves,
    val_rank_key,
)


def _row(
    ticker,
    *,
    val_ret,
    val_bh,
    val_sharpe,
    agent="a",
    ret=0.0,
    sim_dir="x",
    ok=True,
    val_n_trades=8,
    val_max_dd=-0.1,
):
    return {
        "ticker": ticker,
        "agent": agent,
        "ok": ok,
        "sim_dir": sim_dir,
        "val_ret": val_ret,
        "val_buy_hold_ret": val_bh,
        "val_sharpe": val_sharpe,
        "val_n_trades": val_n_trades,
        "val_max_dd": val_max_dd,
        "ret": ret,
        "buy_hold_ret": 0.0,
    }


def test_filter_requires_positive_val_and_beating_buy_hold():
    assert passes_val_filter(_row("A", val_ret=0.05, val_bh=0.01, val_sharpe=1.0))
    assert not passes_val_filter(_row("A", val_ret=-0.02, val_bh=-0.10, val_sharpe=1.0))  # beats BH, but negative
    assert not passes_val_filter(_row("A", val_ret=0.05, val_bh=0.08, val_sharpe=1.0))  # positive, loses to BH
    assert not passes_val_filter(_row("A", val_ret=0.05, val_bh=0.01, val_sharpe=0.0))
    assert not passes_val_filter(_row("A", val_ret=0.05, val_bh=None, val_sharpe=1.0))
    assert not passes_val_filter(_row("A", val_ret=0.05, val_bh=0.01, val_sharpe=1.0, ok=False))


def test_filter_rejects_stuck_and_deep_val_drawdown():
    assert not passes_val_filter(
        _row("A", val_ret=0.4, val_bh=0.0, val_sharpe=2.0, val_n_trades=1)
    )
    assert not passes_val_filter(
        _row("A", val_ret=0.4, val_bh=0.0, val_sharpe=2.0, val_max_dd=-0.5)
    )
    assert passes_val_filter(
        _row("A", val_ret=0.05, val_bh=0.0, val_sharpe=1.0, val_n_trades=5, val_max_dd=-0.34)
    )


def test_selection_ignores_test_metrics():
    base = dict(val_ret=0.05, val_bh=0.01, val_sharpe=1.0)
    good_test = select_sleeves([_row("A", ret=0.9, **base)])
    bad_test = select_sleeves([_row("A", ret=-0.9, **base)])
    assert len(good_test) == len(bad_test) == 1


def test_best_admissible_agent_per_ticker_and_equal_weights():
    rows = [
        _row("A", agent="a1", val_ret=0.04, val_bh=0.0, val_sharpe=1.0),
        _row("A", agent="a2", val_ret=0.06, val_bh=0.0, val_sharpe=3.0),
        # higher Sharpe but negative val -> inadmissible, must not be picked
        _row("A", agent="a3", val_ret=-0.01, val_bh=-0.5, val_sharpe=9.0),
        _row("B", agent="b1", val_ret=0.02, val_bh=0.0, val_sharpe=1.0),
        _row("C", agent="c1", val_ret=-0.03, val_bh=-0.2, val_sharpe=2.0),
    ]
    sleeves = {r["ticker"]: (r["agent"], w) for r, w in select_sleeves(rows)}
    assert set(sleeves) == {"A", "B"}
    assert sleeves["A"][0] == "a2"
    assert sleeves["A"][1] == pytest.approx(0.5)
    assert sleeves["B"][1] == pytest.approx(0.5)


def test_no_admissible_sleeves_returns_empty():
    rows = [_row("A", val_ret=-0.01, val_bh=-0.5, val_sharpe=1.0)]
    assert select_sleeves(rows) == []


def test_failed_rows_rank_last():
    ok = _row("A", val_ret=0.01, val_bh=0.0, val_sharpe=-1.0)
    failed = _row("A", val_ret=None, val_bh=None, val_sharpe=None, ok=False)
    assert val_rank_key(ok) > val_rank_key(failed)


def _write_curve(root: Path, name: str, rets: np.ndarray) -> str:
    sim = root / name
    sim.mkdir(parents=True)
    eq = 1_000_000.0 * np.concatenate([[1.0], np.cumprod(1.0 + rets)])
    times = (1_700_000_000 + 3600 * np.arange(len(eq))).astype(int)
    pd.DataFrame({"time": times, "equity": eq}).to_parquet(sim / "equity.parquet")
    return str(sim)


def test_build_portfolio_weights_follow_val_sharpe(tmp_path):
    n = 50
    sim_a = _write_curve(tmp_path, "a", np.full(n, 0.002))
    sim_b = _write_curve(tmp_path, "b", np.full(n, -0.001))
    rows = [
        _row("A", val_ret=0.05, val_bh=0.0, val_sharpe=3.0, sim_dir=sim_a),
        _row("B", val_ret=0.05, val_bh=0.0, val_sharpe=1.0, sim_dir=sim_b),
        _row("C", val_ret=-0.05, val_bh=-0.1, val_sharpe=5.0, sim_dir=sim_a),
    ]
    out = build_portfolio(rows, out_dir=tmp_path / "out", stamp="t")
    assert out["ok"] is True
    assert out["tickers"] == ["A", "B"]
    assert out["skipped"] == 1
    weights = {a["ticker"]: a["weight"] for a in out["agents"]}
    assert weights["A"] == pytest.approx(0.5)
    assert weights["B"] == pytest.approx(0.5)
    expected = (1.0 + 0.5 * 0.002 + 0.5 * -0.001) ** n - 1.0
    assert out["ret"] == pytest.approx(expected, rel=1e-6)
    assert (tmp_path / "out" / "portfolio_t" / "summary.json").exists()


def test_build_portfolio_without_survivors_is_not_ok(tmp_path):
    out = build_portfolio(
        [_row("A", val_ret=-0.1, val_bh=-0.2, val_sharpe=1.0)],
        out_dir=tmp_path,
        stamp="t",
    )
    assert out["ok"] is False
    assert out["n_tickers"] == 0


def test_default_universes_are_clean():
    assert len(DEFAULT_TOP30) == 30
    assert len(set(DEFAULT_TOP30)) == 30
    assert DEFAULT_TOP30[: len(DEFAULT_TOP10)] == DEFAULT_TOP10


def test_rl_top30_config_matches_default_universe():
    path = Path(__file__).resolve().parents[1] / "configs" / "rl_top30.json"
    if not path.exists():
        pytest.skip("configs/ not mounted")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    assert tuple(cfg["tickers"]) == DEFAULT_TOP30


def test_default_universe_has_local_data():
    root = Path("data/moex_universe_backup/parquet")
    if not root.exists():
        pytest.skip("local MOEX backup not mounted")
    missing = [t for t in DEFAULT_TOP30 if not (root / f"{t}_10m.parquet").exists()]
    assert not missing, f"no 10m backup for: {missing}"


def test_selected_sleeves_do_not_depend_on_holdout_availability(tmp_path):
    base = dict(val_ret=0.05, val_bh=0.0, val_sharpe=1.0)
    val_winner = _row("A", agent="winner", ok=False, sim_dir=None, **base)
    val_winner.update(val_ok=True, val_stability_sharpe=2.0, val_windows=[{}])
    other = _row("A", agent="other", **base)
    other.update(val_ok=True, val_stability_sharpe=1.0, val_windows=[{}])
    assert [row["agent"] for row, _ in select_sleeves([val_winner, other])] == ["winner"]
    result = build_portfolio([val_winner, other], out_dir=tmp_path, stamp="t")
    assert not result["ok"]
    assert "holdout equity missing" in result["error"]


def test_high_full_validation_sharpe_cannot_hide_regime_instability():
    row = _row("A", val_ret=0.3, val_bh=0.0, val_sharpe=7.0)
    row.update(val_ok=True, val_stability_sharpe=-0.3, val_windows=[{}, {}])
    assert not passes_val_filter(row)


def test_year_of_synthetic_portfolio_is_reported_as_synthetic(tmp_path):
    start = pd.Timestamp("2025-01-03 18:00", tz="Europe/Moscow")
    end = pd.Timestamp("2026-01-05 18:00", tz="Europe/Moscow")
    observed = pd.date_range(start, end, freq="B")
    sim = tmp_path / "sber"
    sim.mkdir()
    pd.DataFrame({
        "time": observed.as_unit("s").asi8,
        "equity": 1_000_000.0 * 1.008 ** np.arange(len(observed)),
    }).to_parquet(sim / "equity.parquet")
    result = build_portfolio(
        [_row("SBER", val_ret=0.1, val_bh=0.0, val_sharpe=1.0, sim_dir=str(sim))],
        out_dir=tmp_path, stamp="t",
    )
    assert result["trailing_year"]["ret"] > 5.0
    assert result["trailing_year"]["max_dd"] == 0.0
    assert result["synthetic"] is True
    assert result["portfolio_rebalance_costs_included"] is False
