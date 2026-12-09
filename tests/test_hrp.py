import numpy as np

from traider.portfolio.hrp import hrp_long_short_from_scores, hrp_weights


def test_hrp_weights_sum_and_positive():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, size=(200, 5))
    cov = np.cov(x, rowvar=False)
    w = hrp_weights(cov, gross=1.0)
    assert w.shape == (5,)
    assert abs(float(w.sum()) - 1.0) < 1e-6
    assert (w >= -1e-12).all()


def test_hrp_long_short():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.01, size=(300, 6))
    cov = np.cov(x, rowvar=False)
    scores = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    w = hrp_long_short_from_scores(scores, cov, gross=1.0, k_long=2, k_short=2)
    assert abs(float(np.sum(w[w > 0])) - 0.5) < 1e-5
    assert abs(float(np.sum(w[w < 0])) + 0.5) < 1e-5
