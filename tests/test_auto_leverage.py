from __future__ import annotations

from traider.live.auto_leverage import pick_auto_leverage


def test_flat_scores_stay_at_1x():
    out = pick_auto_leverage([0.5, 0.51, 0.49, 0.5], max_leverage=5.0)
    assert out["leverage"] == 1.0


def test_strong_edge_raises_leverage():
    out = pick_auto_leverage([0.9, 0.85, 0.2, 0.15, 0.1], max_leverage=5.0)
    assert out["leverage"] >= 3.0


def test_margin_cap_limits():
    out = pick_auto_leverage(
        [0.95, 0.9, 0.1, 0.05],
        max_leverage=5.0,
        margin={"max_implied_leverage": 2.0},
    )
    assert out["leverage"] <= 2.0
    assert out["cap"] == 2.0


def test_prefs_ceiling():
    out = pick_auto_leverage(
        [0.95, 0.9, 0.1, 0.05],
        max_leverage=5.0,
        prefs_default=2.0,
    )
    assert out["leverage"] <= 2.0
