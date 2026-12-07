"""Rotor-inertia yaw compensation in preprocessing: off = unchanged, on = subtracts j_r * Y.d(u_lag)/dt."""

import numpy as np, pandas as pd
from loupe.physics.fit_theta import preprocess
from loupe.physics.allocation import SIGN_QUAD_X
from loupe.physics.phys_model import Theta


def _df(n=500, seed=0):
    r = np.random.default_rng(seed)
    t = np.arange(n) / 100.0
    d = {
        c: r.normal(size=n).cumsum() * 0.01
        for c in ["fb_x", "fb_y", "fb_z", "w_x", "w_y", "w_z", "wdot_x", "wdot_y", "wdot_z"]
    }
    for i in range(4):
        d[f"u_{i}"] = 0.5 + 0.1 * np.sin(2 * np.pi * (1 + i) * t)
    return pd.DataFrame(d)


def test_off_is_unchanged():
    d = _df()
    a = preprocess(d, fc_hz=10.0, u_tau_s=0.03, u_fc_hz=10.0)
    b = preprocess(d, fc_hz=10.0, u_tau_s=0.03, u_fc_hz=10.0, yaw_jr=0.0)
    pd.testing.assert_frame_equal(a, b)


def test_on_subtracts_reaction_term():
    d = _df()
    a = preprocess(d, fc_hz=10.0, u_tau_s=0.045, u_fc_hz=10.0)
    b = preprocess(d, fc_hz=10.0, u_tau_s=0.045, u_fc_hz=10.0, yaw_jr=0.5)
    ud = np.gradient(a[[f"u_{i}" for i in range(4)]].to_numpy(), 0.01, axis=0) @ SIGN_QUAD_X[2]
    assert np.allclose(b.wdot_z.to_numpy(), a.wdot_z.to_numpy() - 0.5 * ud)
    assert np.allclose(b[["wdot_x", "wdot_y", "u_0"]].to_numpy(), a[["wdot_x", "wdot_y", "u_0"]].to_numpy())


def test_theta_pre_carries_yaw_jr():
    assert "yaw_jr" not in (Theta(u_tau_s=0.03).pre or {})
    assert Theta(u_tau_s=0.045, yaw_jr=0.7).pre["yaw_jr"] == 0.7
