from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from traider.models.cross_sectional.network import CrossSectionalNetwork, fit_network, predict_network


def test_training_mask_excludes_unfitted_dates_and_unavailable_targets():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(24, 4, 3)).astype(np.float32)
    y = np.repeat(x[..., :1] / 100, 3, axis=-1)
    x[2, 1, :] = np.nan
    y[:, :, 2] = np.nan
    mask = np.array([day % 3 != 1 for day in range(len(x))])
    model = fit_network(x, y, mask, seed=7, epochs=1)
    altered_x = x.copy()
    altered_y = y.copy()
    altered_x[~mask] = 100
    altered_y[~mask] = 1
    altered_y[2, 1] = 100
    control = fit_network(altered_x, altered_y, mask, seed=7, epochs=1)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, control.state_dict()[key], rtol=0, atol=0)
    assert model.trained_horizons.tolist() == [True, True, False]


def test_predictions_are_causal_permutation_equivariant_and_reloadable():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(26, 5, 3)).astype(np.float32)
    y = np.repeat(x[..., :1] / 100, 3, axis=-1)
    x[16, 2, :] = np.nan
    x[17, :, :] = np.nan
    model = fit_network(x, y, np.arange(len(x)) < 15, seed=13, epochs=1)
    score = predict_network(model, x)
    assert np.isnan(score[16, 2])
    assert np.isnan(score[17]).all()
    assert np.isfinite(score[16, [0, 1, 3, 4]]).all()

    changed_future = x.copy()
    changed_future[19:] += 50
    np.testing.assert_array_equal(score[:19], predict_network(model, changed_future)[:19])
    order = [4, 1, 2, 0, 3]
    np.testing.assert_allclose(score[:, order], predict_network(model, x[:, order]), atol=1e-6)

    restored = CrossSectionalNetwork(**model.get_config())
    restored.load_state_dict(model.state_dict())
    np.testing.assert_array_equal(score, predict_network(restored, x))
