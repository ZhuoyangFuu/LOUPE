"""The tied aero moment recovers a known constant, keeps its sign, and leaves the other PINN parameters alone."""

import numpy as np
from loupe.physics.phys_model import Theta, predict
from loupe.physics.fit_theta import fit_aero_moment_tied, tie_aero
from loupe.learn.pinn import PhysLayer


def _th(**k):
    return Theta(
        a1=7.6,
        a2=0.0,
        d_x=0.2,
        d_y=0.1,
        d_z=0.2,
        b_r=9.0,
        b_p=7.5,
        b_y=1.6,
        j_x=0,
        j_y=0,
        j_z=0,
        r_x=1,
        r_y=1,
        r_z=1,
        **k,
    )


def _flights(m, n=5, seed=0):
    rng = np.random.default_rng(seed)
    th = tie_aero(_th(), m)
    F = []
    for _ in range(n):
        N = 2000
        vb = rng.normal(0, 1.5, (N, 3))
        w = rng.normal(0, 0.2, (N, 3))
        u = rng.uniform(0.25, 0.4, (N, 4))
        y = predict(vb, w, u, th) + rng.normal(0, 0.05, (N, 6)) + np.array([0, 0, 0, 0.7, -0.4, 0.0])
        F.append((vb, w, u, y, np.ones(N, bool)))
    return F


def test_recovers_constant_and_tie():
    F = _flights(2.5)
    m, info = fit_aero_moment_tied(F, [_th()] * len(F))
    assert abs(m - 2.5) < 0.05 and info["m_ci95"][0] < 2.5 < info["m_ci95"][1]
    t = tie_aero(_th(), m)
    assert np.isclose(t.m_p, m) and np.isclose(t.m_r, -m * 9.0 / 7.5)


def test_sign_constraint():
    F = _flights(-2.0)
    m, info = fit_aero_moment_tied(F, [_th()] * len(F))
    assert m == 0.0 and info["m_unconstrained"] < -1.5


def test_phys_layer_default_trains_aero():
    p = PhysLayer(_th(m_r=-1.0, m_p=1.0))
    assert p.p["m_r"].requires_grad and p.p["m_p"].requires_grad
