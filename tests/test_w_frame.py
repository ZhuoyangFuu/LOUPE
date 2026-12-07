"""World-frame external-force nuisance and the w_z box are off by default and exact."""

import numpy as np
from loupe.physics.phys_model import Theta
from loupe.physics.nuisance_map import N_matrix
from loupe.physics.joint_solve import nu_bounds, joint_solve


def _th():
    return Theta(
        a1=7.6, a2=0.0, d_x=0.2, d_y=0.1, d_z=0.2, b_r=9.0, b_p=8.5, b_y=1.6, j_x=0, j_y=0, j_z=0, r_x=1, r_y=1, r_z=1
    )


def test_identity_rotation_equals_body_frame():
    rng = np.random.default_rng(0)
    u = rng.uniform(0.2, 0.5, (7, 4))
    th = _th()
    R = np.broadcast_to(np.eye(3), (7, 3, 3))
    assert np.allclose(N_matrix(u, th, w_R=R), N_matrix(u, th))


def test_world_columns_are_rotated_unit_vectors():
    th = _th()
    a = 0.3
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])  # roll a, body->NED
    N = N_matrix(np.full((1, 4), 0.3), th, w_R=R[None])[0]
    for j in range(3):
        assert np.allclose(N[0:3, 1 + j], R.T[:, j])  # body components of the NED unit force e_j
    assert np.allclose(N[3:, 1:4], 0)


def test_default_bounds_unchanged_and_wz_box():
    lo, hi = nu_bounds((0.8, 1.25), 3.0, 0.05)
    assert np.allclose(lo, [-0.2, -3, -3, -3, -0.05, -0.05]) and np.allclose(hi, [0.25, 3, 3, 3, 0.05, 0.05])
    lo, hi = nu_bounds((0.8, 1.25), 3.0, 0.05, wz_max=0.0)
    assert lo[3] == 0 and hi[3] == 0 and lo[1] == -3


def test_wz_zero_forces_vertical_misfit_into_s_or_rotors():
    rng = np.random.default_rng(1)
    th = _th()
    L = 100
    u = np.full((1, L, 4), 0.33)
    from loupe.physics.nuisance_map import G_matrix

    N = N_matrix(u, th)
    G = G_matrix(u, th)
    r = np.zeros((1, L, 6))
    r[..., 2] = 1.5 + 0.01 * rng.standard_normal((1, L))  # upward misfit
    sig = np.array([0.02, 0.02, 0.04, 1.0, 1.0, 0.05])
    out0 = joint_solve(r, N, G, sig, mu=1.0, s_bounds=(0.8, 1.25), w_max=3.0, c_max=0.05)
    out1 = joint_solve(r, N, G, sig, mu=1.0, s_bounds=(0.8, 1.25), w_max=3.0, c_max=0.05, wz_max=0.0)
    assert abs(out1["nu"][0, 3]) < 1e-9
    fz = lambda o: -(o["nu"][0, 0]) * u[0, 0].sum() * th.a1 + o["nu"][0, 3]  # vertical force explained by s and w_z
    assert abs(fz(out1) - 1.5) < 0.05 and abs(fz(out0) - 1.5) < 0.05
