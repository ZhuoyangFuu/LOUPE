"""Quadrotor allocation geometry.

PX4 ``quad_x`` motor order: 0 front-right, 1 rear-left, 2 front-left, 3 rear-right.
Motors 0 and 1 spin CCW, 2 and 3 CW. Body frame FRD, thrust along -z_b.

Allocation from per-motor thrust T (4,) to body torques (roll, pitch, yaw):

    roll  = (l/sqrt2) * (-T0 + T1 + T2 - T3)
    pitch = (l/sqrt2) * ( T0 - T1 + T2 - T3)
    yaw   =  k_q      * ( T0 + T1 - T2 - T3)

Everything here is in "specific" units (per unit mass / inertia) once combined
with the fitted theta in :mod:`phys_model`, so ``B`` is only the sign pattern
times the geometric scales.
"""

from __future__ import annotations

import numpy as np

# Sign pattern S (3,4): rows roll, pitch, yaw; columns motor 0..3 (quad_x, PX4 order).
SIGN_QUAD_X = np.array([[-1.0, 1.0, 1.0, -1.0], [1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0]])

# PX4 quad_x mixer: motor command from (roll, pitch, yaw, thrust) demand.
# Rows per motor: [roll sign, pitch sign, yaw sign, 1]. Signs are S^T.
MIXER_QUAD_X = np.column_stack([SIGN_QUAD_X.T, np.ones(4)])  # (4,4)


def B(l: float, kq: float) -> np.ndarray:
    """Torque allocation matrix (3,4): tau = B @ T for arm length ``l`` [m] and yaw coefficient ``kq``."""
    scale = np.array([l / np.sqrt(2.0), l / np.sqrt(2.0), kq])
    return scale[:, None] * SIGN_QUAD_X


def B_from_rows(b_r: float, b_p: float, b_y: float) -> np.ndarray:
    """Allocation with per-row scales already divided by inertia (b_r = l/(sqrt2 Jxx) etc.)."""
    return np.array([b_r, b_p, b_y])[:, None] * SIGN_QUAD_X


def mixer_command(ctrl: np.ndarray, M: np.ndarray = MIXER_QUAD_X) -> np.ndarray:
    """Nominal quad_x mixer: u = clip(M @ ctrl, 0, 1).

    ``ctrl`` is (..., 4) = (roll, pitch, yaw, thrust) demand from ``actuator_controls_0``.
    This is the command the controller *intended* before any firmware-side injection.
    """
    ctrl = np.asarray(ctrl, dtype=float)
    return np.clip(ctrl @ M.T, 0.0, 1.0)


def sign_consistent_permutations():
    """The 8 motor-order permutations that keep a valid X geometry.

    A permutation is a relabeling of the four arms such that diagonally opposite
    motors stay opposite (so the roll/pitch/yaw sign pattern is still an X with
    alternating spin). These are the dihedral symmetries of the square (8).
    Returns a list of tuples ``perm`` meaning: PX4 motor ``j`` is dataset column ``perm[j]``
    (so ``T_px4 = T_dataset[:, perm]``).
    """
    # positions of motors on the square in angular order: 0 FR, 2 FL, 1 RL, 3 RR
    ring = [0, 2, 1, 3]
    perms = []
    for rot in range(4):
        for flip in (False, True):
            r = ring[rot:] + ring[:rot]
            if flip:
                r = [r[0]] + r[1:][::-1]
            perm = [0] * 4
            for pos, m in enumerate(r):
                perm[ring[pos]] = m
            perms.append(tuple(perm))
    # Keep unique
    out = []
    for p in perms:
        if p not in out:
            out.append(p)
    assert len(out) == 8, out
    return out


def fit_row_scales(T: np.ndarray, tau: np.ndarray, perm=(0, 1, 2, 3)):
    """Least-squares row scales (b_r, b_p, b_y) for a given motor permutation.

    ``T`` (N,4) per-motor thrust proxy in dataset order; ``tau`` (N,3) measured
    angular acceleration minus gyroscopic terms. Returns scales (3,) and residual RMS.
    """
    Tp = np.asarray(T)[:, list(perm)]
    scales = np.zeros(3)
    res = 0.0
    for r in range(3):
        xr = Tp @ SIGN_QUAD_X[r]
        denom = float(xr @ xr) + 1e-12
        scales[r] = float(xr @ tau[:, r]) / denom
        e = tau[:, r] - scales[r] * xr
        res += float(e @ e)
    return scales, np.sqrt(res / (3 * len(Tp)))


def discover_motor_order(T: np.ndarray, tau: np.ndarray, require_positive_yaw: bool = True):
    """Pick the permutation with positive row scales and the lowest residual.

    Roll and pitch scales must be positive (geometry). The yaw scale sign encodes the spin
    convention; with ``require_positive_yaw=False`` a negative yaw scale is accepted and reported
    (the physics model is indifferent to the sign of b_y).
    """
    best = None
    rows = []
    for perm in sign_consistent_permutations():
        s, r = fit_row_scales(T, tau, perm)
        rows.append((perm, s, r))
        ok = bool(s[0] > 0 and s[1] > 0 and (s[2] > 0 or not require_positive_yaw))
        if ok and (best is None or r < best[2]):
            best = (perm, s, r)
    return best, rows
