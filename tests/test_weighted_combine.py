"""Weighted combination: Exp(1) under H0, w = 1 equals Fisher, small w approaches the main channel alone."""

import numpy as np
from loupe.detect.conformal import weighted_exp_combine, fisher_combine


def test_w1_is_fisher():
    rng = np.random.default_rng(0)
    a, b = rng.uniform(size=1000), rng.uniform(size=1000)
    z, p = weighted_exp_combine(a, b, 1.0)
    assert np.allclose(p, fisher_combine([a, b])[1], rtol=1e-8, atol=1e-12)


def test_null_is_uniform():
    rng = np.random.default_rng(1)
    a, b = rng.uniform(size=200000), rng.uniform(size=200000)
    for w in (0.1, 0.25, 0.5, 0.9):
        z, p = weighted_exp_combine(a, b, w)
        assert abs(z.mean() - 1.0) < 0.01 and abs(np.mean(p < 0.01) - 0.01) < 0.002


def test_small_w_tracks_main():
    rng = np.random.default_rng(2)
    a, b = rng.uniform(size=1000), rng.uniform(size=1000)
    z, _ = weighted_exp_combine(a, b, 1e-3)
    assert np.allclose(z, -np.log(a), atol=0.02)
