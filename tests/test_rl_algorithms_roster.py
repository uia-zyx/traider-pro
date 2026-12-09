"""Roster must expose ≥10 distinct single-ticker agents."""
from __future__ import annotations

from traider.rl.algorithms import default_agent_roster


def test_default_roster_at_least_ten_unique():
    roster = default_agent_roster(10)
    assert len(roster) >= 10
    names = [a.name for a in roster]
    assert len(set(names)) == len(names)
    algos = {a.algo for a in roster}
    assert algos & {"dqn", "qrdqn", "ppo", "rppo"}
