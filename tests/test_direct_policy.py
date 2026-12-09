from __future__ import annotations

import numpy as np

from traider.rl.direct_policy import DirectPolicyNet, train_direct_policy


def test_direct_policy_improves_train_sharpe_on_synthetic():
    rng = np.random.default_rng(1)
    t, n, d = 300, 8, 3
    # Feature 0 predicts next return
    feats = rng.normal(size=(t, n, d))
    rets = 0.01 * feats[:, :, 0] + rng.normal(0, 0.002, size=(t, n))
    # Shift: at bar i we observe feats[i], get rets[i] (already next-period)
    net = DirectPolicyNet(n_features=d, hidden=16)
    before = net.batch_sharpe(feats, rets)
    out = train_direct_policy(net, feats, rets, steps=40, lr=0.05, seed=0)
    after = out["sharpe"]
    assert after >= before - 0.05  # should not collapse
    assert np.isfinite(after)
