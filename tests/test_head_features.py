"""Closed-loop command features: causal, invariant to the motor index, zero shift on steady commands."""

import numpy as np

from loupe.head.features import cmd_features


def commands(n=120, seed=0):
    return 0.5 + 0.02 * np.random.default_rng(seed).normal(size=(n, 4))


def test_causal():
    u = commands()
    v = u.copy()
    v[80:] += 0.2
    assert (cmd_features(u)[:80] == cmd_features(v)[:80]).all()


def test_motor_index_invariant():
    u = commands()
    assert np.allclose(cmd_features(u), cmd_features(u[:, [2, 0, 3, 1]]), atol=1e-5)


def test_steady_commands_have_no_shift():
    u = np.tile([0.4, 0.5, 0.6, 0.5], (50, 1))
    f = cmd_features(u)
    assert np.allclose(f[:, 4:], 0, atol=1e-5) and np.allclose(f[:, 0], 1.0, atol=1e-5)


def test_fault_like_step_is_visible():
    u = commands()
    u[60:, 0] += 0.15
    f = cmd_features(u)
    assert f[60, 4] > 1.0 > f[59, 4]
