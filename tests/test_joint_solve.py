import numpy as np
from loupe.physics.phys_model import Theta
from loupe.physics.nuisance_map import G_matrix, N_matrix
from loupe.physics.joint_solve import joint_solve

TH = Theta(a1=20.0, a2=2.0, d_x=0.3, d_y=0.3, d_z=0.3, b_r=100.0, b_p=100.0, b_y=10.0)
SIG = np.array([0.3, 0.3, 0.3, 0.5, 0.5, 0.3])


def _window(rng, L=100, W=8):
    # differential (roll/yaw-like) and common-mode (thrust) variation of u inside the window; the
    # common mode is what separates the thrust scale s from vertical wind w_z
    tt = np.linspace(0, 6, L)
    u = (
        0.5
        + 0.05 * rng.normal(size=(W, L, 4))
        + 0.03 * np.sin(tt)[None, :, None] * np.array([1, -1, 1, -1])
        + 0.05 * np.cos(1.3 * tt)[None, :, None]
    )
    u = np.clip(u, 0, 1)
    G = G_matrix(u, TH)
    N = N_matrix(u, TH)
    return u, G, N


def test_lambda_recovery_noise_free():
    rng = np.random.default_rng(1)
    u, G, N = _window(rng)
    delta_true = np.zeros((8, 4))
    delta_true[:, 1] = -0.2
    delta_true[:, 3] = -0.05
    r = np.einsum("wtij,wj->wti", G, delta_true)
    out = joint_solve(r, N, G, SIG, mu=0.0, outer_iters=60)
    assert np.allclose(out["delta"], delta_true, atol=1e-3)
    assert np.all(out["motor_idx"] == 1)


def test_nu_recovery_with_noise():
    rng = np.random.default_rng(2)
    u, G, N = _window(rng, W=16)
    nu_true = np.array([0.10, 1.0, -0.5, 0.3, 0.02, -0.01])  # s = 1.10, wind, CoM
    r = np.einsum("wtij,j->wti", N, nu_true) + rng.normal(size=(16, 100, 6)) * SIG * 0.5
    out = joint_solve(r, N, G, SIG, mu=0.1, outer_iters=30)
    assert np.all(np.abs(out["nu"][:, 0] - 0.10) < 0.01), out["nu"][:, 0]
    assert np.all(np.abs(out["nu"][:, 1:3] - nu_true[1:3]) < 0.05)
    # w_z is confounded with the thrust scale s (both act on the fb_z row; separable only through
    # common-mode thrust variation), so it is ~40x less identifiable than w_x, w_y.
    assert np.all(np.abs(out["nu"][:, 3] - nu_true[3]) < 0.3)
    assert np.all(np.abs(out["lam"] - 1.0) < 0.02), out["lam"]


def test_single_motor_injection_with_nuisance():
    rng = np.random.default_rng(3)
    u, G, N = _window(rng, W=16)
    nu_true = np.array([0.05, 0.5, -0.2, 0.0, 0.0, 0.0])
    delta_true = np.zeros(4)
    delta_true[2] = -0.15  # lambda_2 = 0.85
    r = (
        np.einsum("wtij,j->wti", N, nu_true)
        + np.einsum("wtij,j->wti", G, delta_true)
        + rng.normal(size=(16, 100, 6)) * SIG * 0.5
    )
    out = joint_solve(r, N, G, SIG, mu=0.1, outer_iters=30)
    assert np.all(out["motor_idx"] == 2)
    assert np.all(np.abs(out["lam"][:, 2] - 0.85) < 0.03), out["lam"][:, 2]
    assert np.all(np.abs(out["lam"][:, [0, 1, 3]] - 1.0) < 0.03)


def test_com_offset_not_in_rotor_subspace():
    """A pure CoM offset must be absorbed by nu, not delta."""
    rng = np.random.default_rng(4)
    u, G, N = _window(rng, W=8)
    nu_true = np.array([0.0, 0.0, 0.0, 0.0, 0.02, 0.0])
    r = np.einsum("wtij,j->wti", N, nu_true) + rng.normal(size=(8, 100, 6)) * SIG * 0.3
    out = joint_solve(r, N, G, SIG, mu=0.1, outer_iters=30)
    assert np.all(np.abs(out["delta"]) < 0.02)
    assert np.all(np.abs(out["nu"][:, 4] - 0.02) < 0.01)


def test_modes_run():
    rng = np.random.default_rng(5)
    u, G, N = _window(rng, W=4)
    r = rng.normal(size=(4, 100, 6)) * SIG
    for mode in ["joint", "sequential", "no_nuisance"]:
        out = joint_solve(r, N, G, SIG, mu=0.1, mode=mode)
        assert out["delta"].shape == (4, 4) and np.all(out["delta"] <= 0) and np.all(out["delta"] >= -1)
