import numpy as np
from loupe.physics.allocation import (
    SIGN_QUAD_X,
    MIXER_QUAD_X,
    B,
    mixer_command,
    sign_consistent_permutations,
    discover_motor_order,
)


def test_sign_pattern_and_mixer_consistency():
    # mixer rows = S^T with thrust column 1
    assert np.allclose(MIXER_QUAD_X[:, :3], SIGN_QUAD_X.T)
    assert np.allclose(MIXER_QUAD_X[:, 3], 1)
    # pure thrust demand -> equal motors; positive roll demand -> motors 1,2 (left) up, 0,3 down
    u = mixer_command(np.array([0.0, 0.0, 0.0, 0.5]))
    assert np.allclose(u, 0.5)
    u = mixer_command(np.array([0.1, 0.0, 0.0, 0.5]))
    assert u[1] > 0.5 and u[2] > 0.5 and u[0] < 0.5 and u[3] < 0.5


def test_B_shape_and_rows():
    Bm = B(0.2, 0.01)
    assert Bm.shape == (3, 4)
    assert np.allclose(Bm[0], 0.2 / np.sqrt(2) * SIGN_QUAD_X[0])
    assert np.allclose(Bm[2], 0.01 * SIGN_QUAD_X[2])


def test_permutations_are_eight_and_valid():
    perms = sign_consistent_permutations()
    assert len(perms) == 8 and (0, 1, 2, 3) in perms
    for p in perms:
        assert sorted(p) == [0, 1, 2, 3]
        # opposite pairs (0,1) and (2,3) must map to opposite pairs
        assert {p[0], p[1]} in ({0, 1}, {2, 3})


def test_motor_order_discovery():
    rng = np.random.default_rng(0)
    N = 2000
    T = 5.0 + rng.normal(0, 1.0, (N, 4))
    true_scales = np.array([80.0, 90.0, 8.0])
    tau = (T @ SIGN_QUAD_X.T) * true_scales + rng.normal(0, 0.2, (N, 3))
    best, rows = discover_motor_order(T, tau)
    assert best[0] == (0, 1, 2, 3)
    assert np.allclose(best[1], true_scales, rtol=0.05)
    # permute the dataset columns and check recovery
    perm = (2, 3, 1, 0)  # PX4 motor j is stored in dataset column perm[j]
    T_ds = np.zeros_like(T)
    for j in range(4):
        T_ds[:, perm[j]] = T[:, j]
    best2, _ = discover_motor_order(T_ds, tau)
    assert best2[0] == perm
    assert np.allclose(T_ds[:, list(best2[0])], T)
    assert np.allclose(best2[1], true_scales, rtol=0.05)
