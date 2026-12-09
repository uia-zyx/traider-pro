"""Longevity ops: scheduled retrain + champion/challenger promotion stub."""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def promote_challenger(
    *,
    champion_path: Path,
    challenger_path: Path,
    registry_dir: Path,
    metrics_champion: dict[str, Any],
    metrics_challenger: dict[str, Any],
    min_sharpe_lift: float = 0.1,
    max_dd_worsen: float = 0.05,
) -> dict[str, Any]:
    """Promote challenger if holdout Sharpe improves and DD not much worse."""
    registry_dir.mkdir(parents=True, exist_ok=True)
    c_sh = float(metrics_challenger.get("sharpe") or metrics_challenger.get("auc") or 0.0)
    h_sh = float(metrics_champion.get("sharpe") or metrics_champion.get("auc") or 0.0)
    c_dd = abs(float(metrics_challenger.get("max_dd") or 0.0))
    h_dd = abs(float(metrics_champion.get("max_dd") or 0.0))
    ok = (c_sh >= h_sh + min_sharpe_lift) and (c_dd <= h_dd + max_dd_worsen)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    decision = {
        "promoted": ok,
        "at": stamp,
        "champion": str(champion_path),
        "challenger": str(challenger_path),
        "metrics_champion": metrics_champion,
        "metrics_challenger": metrics_challenger,
    }
    (registry_dir / f"decision_{stamp}.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if ok and challenger_path.exists():
        backup = registry_dir / f"champion_backup_{stamp}{champion_path.suffix}"
        if champion_path.exists():
            shutil.copy2(champion_path, backup)
        shutil.copy2(challenger_path, champion_path)
        decision["backup"] = str(backup)
    return decision
