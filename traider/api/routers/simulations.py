"""List and inspect alpha→portfolio simulation runs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from traider.api.deps import log_dir

router = APIRouter(prefix="/sims", tags=["sims"])


def _logs_root() -> Path:
    return log_dir().parent


def _sims_root() -> Path:
    return _logs_root() / "sims"


def _rl_sims_root() -> Path:
    return _logs_root() / "simulations"


def _candidate_roots() -> list[Path]:
    return [_sims_root(), _rl_sims_root()]


def _safe_run(run_id: str) -> Path:
    run_id = run_id.strip().lstrip("/")
    if ".." in run_id or "/" in run_id or "\\" in run_id:
        raise HTTPException(status_code=400, detail="invalid run id")
    for root in _candidate_roots():
        path = (root / run_id).resolve()
        base = root.resolve()
        if str(path).startswith(str(base)) and path.is_dir():
            return path
    raise HTTPException(status_code=404, detail="run not found")


def _load_metrics(path: Path) -> dict:
    for name in ("e2e_metrics.json", "metrics.json", "summary.json"):
        meta = path / name
        if not meta.exists():
            continue
        try:
            return json.loads(meta.read_text(encoding="utf-8"))
        except Exception:
            continue
    return {}


def _item_from_dir(p: Path, *, run_id: str | None = None, legacy: bool = False) -> dict:
    m = _load_metrics(p)
    st = p.stat()
    return {
        "id": run_id or p.name,
        "path": str(p),
        "mtime": st.st_mtime,
        "ret": m.get("ret"),
        "sharpe": m.get("sharpe"),
        "max_dd": m.get("max_dd"),
        "n_trades": m.get("n_trades"),
        "n_tickers": m.get("n_tickers"),
        "model_path": m.get("model_path"),
        "holdout_cut": m.get("holdout_cut"),
        "created_at": m.get("created_at"),
        "has_trades": (p / "trades.parquet").exists() or (p / "trades.csv").exists(),
        "has_equity": (p / "equity.parquet").exists(),
        "legacy": legacy,
    }


def _resolve_run(run_id: str) -> Path:
    """Resolve sims/*, legacy_holdout, or logs/backtest_alpha_* folders."""
    if run_id == "legacy_holdout":
        path = log_dir().parent / "backtest_alpha_holdout"
        if path.exists():
            return path
        raise HTTPException(status_code=404, detail="run not found")
    # Allow explicit legacy folder names under logs/
    logs = log_dir().parent
    cand = logs / run_id
    if (
        run_id.startswith("backtest_alpha")
        and cand.is_dir()
        and ((cand / "e2e_metrics.json").exists() or (cand / "metrics.json").exists())
    ):
        return cand
    return _safe_run(run_id)


@router.get("")
def list_sims(limit: int = 200) -> list[dict]:
    items: list[dict] = []
    for root in _candidate_roots():
        if not root.exists():
            continue
        dirs = sorted(
            [p for p in root.iterdir() if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for p in dirs:
            items.append(_item_from_dir(p))
    # Older holdout dirs written before logs/sims/
    logs = _logs_root()
    for p in sorted(logs.glob("backtest_alpha*"), key=lambda x: x.stat().st_mtime, reverse=True):
        if not p.is_dir():
            continue
        if not (
            (p / "e2e_metrics.json").exists()
            or (p / "metrics.json").exists()
            or (p / "summary.json").exists()
        ):
            continue
        rid = "legacy_holdout" if p.name == "backtest_alpha_holdout" else p.name
        items.append(_item_from_dir(p, run_id=rid, legacy=True))
    items.sort(key=lambda x: float(x.get("mtime") or 0), reverse=True)
    return items[:limit]


@router.get("/{run_id}")
def get_sim(run_id: str) -> dict:
    path = _resolve_run(run_id)
    m = _load_metrics(path)
    return {
        "id": run_id,
        "path": str(path),
        "metrics": m,
        "files": {
            "equity": (path / "equity.parquet").exists(),
            "trades": (path / "trades.parquet").exists() or (path / "trades.csv").exists(),
            "weights": (path / "weights.parquet").exists(),
        },
    }


@router.get("/{run_id}/equity")
def sim_equity(run_id: str, limit: int = Query(default=5000, ge=100, le=50_000)) -> dict:
    path = _resolve_run(run_id) / "equity.parquet"
    if not path.exists():
        raise HTTPException(status_code=404, detail="equity not found")
    df = pd.read_parquet(path)
    if len(df) > limit:
        step = max(1, len(df) // limit)
        df = df.iloc[::step]
    return {
        "time": df["time"].astype(int).tolist(),
        "equity": df["equity"].astype(float).tolist(),
        "n": int(len(df)),
    }


@router.get("/{run_id}/trades")
def sim_trades(
    run_id: str,
    limit: int = Query(default=500, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
) -> dict:
    root = _resolve_run(run_id)
    path = root / "trades.parquet"
    if not path.exists():
        csv = root / "trades.csv"
        if not csv.exists():
            return {"trades": [], "total": 0, "offset": offset, "limit": limit}
        df = pd.read_csv(csv)
    else:
        df = pd.read_parquet(path)
    total = int(len(df))
    chunk = df.iloc[offset : offset + limit]
    return {
        "trades": chunk.to_dict(orient="records"),
        "total": total,
        "offset": offset,
        "limit": limit,
    }
