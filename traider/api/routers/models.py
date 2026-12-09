from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from traider.api.deps import checkpoint_dir, log_dir
from traider.api.equity import equity_series
from traider.api.job_results import read_job_json
from traider.api.model_catalog import list_catalog, resolve_catalog_model

router = APIRouter(prefix="/models", tags=["models"])


def _safe_id(model_id: str) -> Path:
    model_id = model_id.strip().lstrip("/")
    if ".." in model_id or model_id.startswith(("\\",)):
        raise HTTPException(status_code=400, detail="invalid id")
    root = checkpoint_dir().resolve()
    path = (root / model_id).resolve()
    if not path.is_relative_to(root):
        raise HTTPException(status_code=400, detail="invalid id")
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="model not found")
    return path


def _rel_id(path: Path) -> str:
    root = checkpoint_dir().resolve()
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path.name


def _load_meta_near(path: Path) -> dict | None:
    candidates = [
        path.with_suffix(".meta.json"),  # alpha_v2.meta.json next to .joblib
        Path(str(path) + ".meta.json"),
        path.parent / f"{path.stem}.meta.json",
    ]
    for cand in candidates:
        try:
            if cand.exists():
                return json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            continue
    return None


def _discover_alpha_models() -> list[dict]:
    root = checkpoint_dir()
    if not root.exists():
        return []
    files = sorted(
        list(root.rglob("*.joblib")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    out = []
    for path in files:
        st = path.stat()
        meta = _load_meta_near(path) or {}
        out.append(
            {
                "id": _rel_id(path),
                "name": meta.get("run_name") or path.stem,
                "path": str(path),
                "size": st.st_size,
                "mtime": st.st_mtime,
                "kind": "alpha",
                "run_name": meta.get("run_name") or path.stem,
                "backend": meta.get("backend"),
                "tickers": meta.get("tickers"),
                "n_features": meta.get("n_features"),
                "cv_auc_mean": meta.get("cv_auc_mean"),
                "holdout": meta.get("holdout"),
                "feature_version": meta.get("feature_version"),
                "trained_at": meta.get("trained_at"),
                "meta": meta or None,
            }
        )
    return out


def _discover_rl_models() -> list[dict]:
    root = checkpoint_dir() / "rl"
    if not root.exists():
        return []
    files = sorted(root.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for path in files:
        st = path.stat()
        meta = _load_meta_near(path) or {}
        if path.name.endswith(".vecnormalize.pkl"):
            continue
        holdout = meta.get("holdout") if isinstance(meta.get("holdout"), dict) else {}
        out.append(
            {
                "id": _rel_id(path),
                "name": meta.get("agent") or path.stem,
                "path": str(path),
                "size": st.st_size,
                "mtime": st.st_mtime,
                "kind": "rl",
                "run_name": meta.get("run_id") or path.stem,
                "backend": meta.get("algo"),
                "tickers": [meta["ticker"]] if meta.get("ticker") else None,
                "holdout": holdout or meta.get("holdout"),
                "trained_at": meta.get("trained_at"),
                "meta": meta or None,
            }
        )
    return out


def _discover_models() -> list[dict]:
    return _discover_alpha_models() + _discover_rl_models()


@router.get("")
def list_models(kind: str | None = None) -> list[dict]:
    items = _discover_models()
    if kind:
        items = [m for m in items if m.get("kind") == kind]
    return items


@router.get("/catalog")
def model_catalog() -> list[dict]:
    return list_catalog(_discover_models())


class CatalogScore(BaseModel):
    id: str = Field(min_length=1, max_length=240)
    tickers: list[str] | None = None
    lookback_days: int = Field(default=400, ge=60, le=2000)
    series_ticker: str | None = None
    series_limit: int = Field(default=800, ge=50, le=12000)


@router.post("/catalog/score")
def score_catalog_model(body: CatalogScore) -> dict:
    from traider.live.auto import get_auto_engine

    entry, path = resolve_catalog_model(body.id, "signal")
    signal = "note_torch" if entry["kind"] == "note_torch" else "alpha"
    try:
        result = get_auto_engine().score(
            model_path=path, tickers=body.tickers, lookback_days=body.lookback_days,
            series_ticker=body.series_ticker, series_limit=body.series_limit, signal=signal,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except (RuntimeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {**{key: value for key, value in result.items() if key != "model_path"}, "model": entry["id"]}


@router.get("/rl/leaderboard")
def rl_leaderboard() -> dict:
    path = checkpoint_dir() / "rl" / "leaderboard.json"
    if not path.exists():
        return {"ok": True, "models": [], "best": None, "n_models": 0}
    try:
        return read_job_json(path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/rl/portfolio/equity")
def rl_portfolio_equity(limit: int = Query(default=5000, ge=100, le=50_000)) -> dict:
    portfolio = rl_leaderboard().get("portfolio")
    out_dir = portfolio.get("out_dir") if isinstance(portfolio, dict) else None
    if not isinstance(out_dir, str):
        raise HTTPException(status_code=404, detail="portfolio equity not found")
    root = (checkpoint_dir() / "rl").resolve()
    run = Path(out_dir).resolve()
    if run.parent != root or not run.name.startswith("portfolio_"):
        raise HTTPException(status_code=404, detail="portfolio equity not found")
    path = (run / "equity.parquet").resolve()
    if path.parent != run:
        raise HTTPException(status_code=404, detail="portfolio equity not found")
    return equity_series(path, limit)


@router.post("/rl/squeeze")
def rl_squeeze() -> dict:
    """Pick best RL, write trade recipe, return next steps (juice after RL)."""
    from traider.live.rl_squeeze import squeeze_summary

    out = squeeze_summary()
    if not out.get("ok"):
        raise HTTPException(status_code=404, detail=out.get("error") or "no RL")
    return out


@router.get("/by-id")
def get_model_query(id: str) -> dict:
    path = _safe_id(id)
    for m in _discover_models():
        if m["id"] == _rel_id(path):
            return m
    raise HTTPException(status_code=404, detail="model not found")


@router.get("/by-id/metrics")
def get_metrics_query(id: str) -> dict:
    path = _safe_id(id)
    meta = _load_meta_near(path) or {}
    root = log_dir().parent
    reports = [
        *root.glob("backtest_alpha*/e2e_metrics.json"),
        *(root / "sims").glob("*/e2e_metrics.json"),
    ]
    extra = None
    if path.suffix == ".joblib":
        for report in sorted(reports, key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                metrics = read_job_json(report)
            except (OSError, ValueError):
                continue
            model_path = metrics.get("model_path")
            if isinstance(model_path, str) and Path(model_path).resolve() == path:
                extra = {**metrics, "_source": str(report)}
                break
    return {"id": _rel_id(path), "metrics": {**meta, "e2e": extra or None}}


@router.delete("/by-id")
def delete_model_query(id: str) -> dict:
    path = _safe_id(id)
    path.unlink(missing_ok=True)
    meta = path.with_suffix(".meta.json")
    if meta.exists():
        meta.unlink(missing_ok=True)
    return {"ok": True}
