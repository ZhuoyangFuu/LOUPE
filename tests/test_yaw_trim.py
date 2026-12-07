"""Bounded yaw-trim nuisance."""

import numpy as np
from loupe.physics.nuisance_map import N_matrix, nu_names
from loupe.physics.joint_solve import joint_solve
from tests.test_joint_solve import TH, SIG, _window


def test_trim_inside_box_is_absorbed():
    rng = np.random.default_rng(3)
    u, G, _ = _window(rng)
    N = N_matrix(u, TH, yaw_trim=True)
    assert N.shape[-1] == 7 and nu_names(False, True)[-1] == "n_z"
    r = np.zeros(u.shape[:2] + (6,))
    r[..., 5] = 0.8  # steady yaw moment inside a 1.0 box
    out = joint_solve(r, N, G, SIG, mu=0.1, yaw_max=1.0)
    assert np.allclose(out["nu"][:, -1], 0.8, atol=0.01) and out["s_res"].max() < 1e-3
    assert np.abs(out["delta"]).max() < 1e-3
    base = joint_solve(r, N_matrix(u, TH), G, SIG, mu=0.1)  # without the column the trim stays in the score
    assert base["s_res"].min() > 1.0


def test_rotor_fault_beyond_box_is_kept():
    rng = np.random.default_rng(4)
    u, G, _ = _window(rng)
    delta = np.zeros((8, 4))
    delta[:, 1] = -0.3
    r = np.einsum("wtij,wj->wti", G, delta)
    out = joint_solve(r, N_matrix(u, TH, yaw_trim=True), G, SIG, mu=0.01, outer_iters=60, yaw_max=0.2)
    assert np.all(np.abs(out["nu"][:, -1]) <= 0.2 + 1e-9)
    assert np.all(out["motor_idx"] == 1) and np.all(out["delta"][:, 1] < -0.2)
