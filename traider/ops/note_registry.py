"""Note-torch model registry: register runs, champion/challenger auto-promote."""
from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def load_holdout_metrics(result_path: Path | str) -> dict[str, Any]:
    raw = json.loads(Path(result_path).read_text(encoding="utf-8"))
    hold = raw.get("holdout") if isinstance(raw.get("holdout"), dict) else raw
    return {
        "ret": float(hold.get("ret") or 0.0),
        "sharpe": float(hold.get("sharpe") or 0.0),
        "max_dd": float(hold.get("max_dd") or 0.0),
        "n_trades": int(hold.get("n_trades") or 0),
        "active_bar_frac": float(hold.get("active_bar_frac") or 0.0),
    }


def decide_promote(
    champion: dict[str, Any] | None,
    challenger: dict[str, Any],
    *,
    min_sharpe_lift: float = 0.05,
    max_dd_worsen: float = 0.04,
    min_challenger_ret: float = 0.0,
) -> dict[str, Any]:
    """Gate: positive ret, not much worse DD, better sharpe (or better ret with safer DD)."""
    c_ret = float(challenger.get("ret") or 0.0)
    c_sh = float(challenger.get("sharpe") or 0.0)
    c_dd = abs(float(challenger.get("max_dd") or 0.0))

    if c_ret <= min_challenger_ret:
        return {"promote": False, "reason": "negative_or_flat_return", "challenger": challenger}

    if champion is None:
        return {"promote": True, "reason": "no_champion", "challenger": challenger}

    h_ret = float(champion.get("ret") or 0.0)
    h_sh = float(champion.get("sharpe") or 0.0)
    h_dd = abs(float(champion.get("max_dd") or 0.0))

    if c_dd > h_dd + max_dd_worsen and c_dd > 0.22:
        return {
            "promote": False,
            "reason": "drawdown_too_deep",
            "champion": champion,
            "challenger": challenger,
        }

    better_sharpe = c_sh >= h_sh + min_sharpe_lift and c_dd <= h_dd + max_dd_worsen
    better_ret_safer = c_ret >= h_ret + 0.02 and c_dd <= h_dd + 0.01 and c_sh >= h_sh - 0.05
    if better_sharpe or better_ret_safer:
        return {
            "promote": True,
            "reason": "improved",
            "champion": champion,
            "challenger": challenger,
            "rule": "sharpe" if better_sharpe else "ret_safer",
        }
    return {
        "promote": False,
        "reason": "no_lift",
        "champion": champion,
        "challenger": challenger,
    }


def register_note_run(run_dir: Path | str, *, registry_dir: Path | str) -> dict[str, Any]:
    run = Path(run_dir)
    reg = Path(registry_dir)
    reg.mkdir(parents=True, exist_ok=True)
    result = run / "result.json"
    if not result.is_file():
        raise FileNotFoundError(result)
    metrics = load_holdout_metrics(result)
    run_id = f"{_utc()}_{uuid.uuid4().hex[:8]}"
    dest = reg / "runs" / run_id
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("best.pt", "note_rppo.pt", "result.json", "REPORT.md"):
        src = run / name
        if src.is_file():
            shutil.copy2(src, dest / name)
    entry = {
        "run_id": run_id,
        "at": _utc(),
        "path": str(dest),
        "holdout": metrics,
        "source": str(run),
    }
    lb_path = reg / "leaderboard.json"
    if lb_path.is_file():
        lb = json.loads(lb_path.read_text(encoding="utf-8"))
    else:
        lb = {"runs": [], "champion": None, "n_runs": 0}
    lb.setdefault("runs", []).append(entry)
    lb["n_runs"] = len(lb["runs"])
    lb["updated_at"] = _utc()
    lb_path.write_text(json.dumps(lb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (reg / f"run_{run_id}.json").write_text(
        json.dumps(entry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return entry


def promote_note_run(
    *,
    challenger_dir: Path | str,
    champion_dir: Path | str,
    registry_dir: Path | str,
    min_sharpe_lift: float = 0.05,
    max_dd_worsen: float = 0.04,
) -> dict[str, Any]:
    chall = Path(challenger_dir)
    champ_dir = Path(champion_dir)
    reg = Path(registry_dir)
    reg.mkdir(parents=True, exist_ok=True)

    chall_result = chall / "result.json"
    chall_pt = chall / "best.pt"
    if not chall_pt.is_file():
        chall_pt = chall / "note_rppo.pt"
    if not chall_result.is_file() or not chall_pt.is_file():
        raise FileNotFoundError("challenger missing best.pt/result.json")

    chall_m = load_holdout_metrics(chall_result)
    champ_pt = champ_dir / "best.pt"
    # Prefer registry champion (train overwrites result.json in-place)
    champ_m = None
    lb_path = reg / "leaderboard.json"
    if lb_path.is_file():
        try:
            lb0 = json.loads(lb_path.read_text(encoding="utf-8"))
            if isinstance(lb0.get("champion"), dict) and lb0["champion"].get("holdout"):
                champ_m = dict(lb0["champion"]["holdout"])
        except Exception:
            champ_m = None
    if champ_m is None:
        champ_result = champ_dir / "result.json"
        # Same dir as challenger → only trust registry; else file is previous champ
        if champ_result.is_file() and champ_dir.resolve() != chall.resolve():
            champ_m = load_holdout_metrics(champ_result)

    decision = decide_promote(
        champ_m,
        chall_m,
        min_sharpe_lift=min_sharpe_lift,
        max_dd_worsen=max_dd_worsen,
    )
    decision["at"] = _utc()
    decision["challenger_dir"] = str(chall)
    decision["champion_dir"] = str(champ_dir)

    # Always register the run
    try:
        entry = register_note_run(chall, registry_dir=reg)
        decision["run_id"] = entry["run_id"]
    except Exception as e:  # noqa: BLE001
        decision["register_error"] = str(e)

    if decision["promote"]:
        champ_dir.mkdir(parents=True, exist_ok=True)
        same = champ_dir.resolve() == chall.resolve()
        if champ_pt.is_file() and not same:
            backup = reg / f"champion_backup_{decision['at']}.pt"
            shutil.copy2(champ_pt, backup)
            decision["backup"] = str(backup)
        if not same:
            shutil.copy2(chall_pt, champ_dir / "best.pt")
            shutil.copy2(chall_pt, champ_dir / "note_rppo.pt")
            shutil.copy2(chall_result, champ_dir / "result.json")
            report = chall / "REPORT.md"
            if report.is_file():
                shutil.copy2(report, champ_dir / "REPORT.md")
        else:
            # In-place train: best.pt already updated; still record champion pointer
            decision["inplace"] = True

        lb_path = reg / "leaderboard.json"
        if lb_path.is_file():
            lb = json.loads(lb_path.read_text(encoding="utf-8"))
        else:
            lb = {"runs": [], "n_runs": 0}
        lb["champion"] = {
            "holdout": chall_m,
            "at": decision["at"],
            "path": str(champ_dir / "best.pt"),
            "run_id": decision.get("run_id"),
        }
        lb["updated_at"] = decision["at"]
        lb_path.write_text(json.dumps(lb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    (reg / f"decision_{decision['at']}.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return decision
