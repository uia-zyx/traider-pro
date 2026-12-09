from __future__ import annotations

import pytest

from traider.eval.metrics import top_days_profit_share


def test_top_days_profit_share_on_simple_path():
    equity = [100.0, 110.0, 120.0, 130.0, 125.0, 126.0]
    times = [1_700_000_000 + i * 86400 for i in range(len(equity))]
    out = top_days_profit_share(equity, times=times, top_n=2)
    assert out["n_days"] == 5
    assert out["total_ret"] == pytest.approx(0.26)
    assert out["top_n_share_of_gains"] > 0.5
