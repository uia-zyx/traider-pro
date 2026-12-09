"""Paper portfolio cfg loads into PortfolioEngine with z_sigma."""
from __future__ import annotations

import json
from pathlib import Path

from traider.live.auto import _engine_from_cfg


def test_portfolio_paper_json_is_z_sigma_lev1():
    path = Path("configs/portfolio_paper.json")
    assert path.exists()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg.pop("note", None)
    eng = _engine_from_cfg(cfg)
    assert eng.weight_mode == "z_sigma"
    assert float(eng.leverage) == 1.0
    assert eng.allow_short is True
