"""Anomaly and nuisance Jacobians.

Residual model per sample t:

    r_t = y_t - y_hat_t(theta) - g_phi(x_t,u_t) = N_t nu + G_t (lambda - 1) + eps_t

Anomaly: T_i -> lambda_i T_i, lambda in [0,1]^4. G(u) in R^(6x4):
    row fhat_z: -T_i ; rows fhat_x, fhat_y: 0 ; torque rows: column i of B_rows * T_i.

Nuisance nu in R^6 = (s, w_x, w_y, w_z, c_x, c_y):
    s   thrust scale (payload):   column [0, 0, -sum T, 0, 0, 0]
    w   external specific force in body frame (wind): I_3 in force rows, 0 in torque rows
    c   CoM displacement (FRD, m) from the thrust centre: torque = (-c) x F = sum T * [c_y, -c_x, 0]
        (per unit mass), divided by inertia. Columns: c_x -> pitch row -sqrt2/l * b_p * sum T,
        c_y -> roll row +sqrt2/l * b_r * sum T. No yaw entry. c is the physical CoM displacement.

Every column of G has a nonzero yaw entry (+-b_y T_i); no column of N does: this is what keeps a
shifted CoM, payload, and wind out of the rotor subspace.

Optional aero block (``aero=(vb, R)``) appends 4 columns, nu = (..., k, W_n, W_e, W_d):
    k   aero scale - 1 (drag change):  column = aero part of y_hat = J vb, J = phys_model.aero_jacobian (drag force rows
        -d vb, aero moment rows m vb)
    W   world-frame (NED) wind [m/s]: airspeed = vb - R^T W, so the columns are -J R_t^T. Unlike the body-frame force w
        they follow the body as it rotates inside the window and tie the wind force to the wind moment.
No yaw entry either, so the rotor yaw signature stays unique.

Optional bounded yaw trim (``yaw_trim=True``) appends one column, nu = (..., n_z): a window-constant yaw moment
[rad/s^2] in the yaw row only. On the real vehicle the yaw rate loop trims a slowly varying unmodeled yaw moment that
follows the commanded yaw differential; simulation has none. Its box comes
from healthy fit flights (a quantile of the 1 s mean yaw residual), so it absorbs the healthy trim but only the part of a
rotor fault's yaw signature that lies inside the healthy range; the rotor columns keep their larger yaw entries.
"""

from __future__ import annotations

import numpy as np

from .allocation import SIGN_QUAD_X
from .phys_model import Theta, thrust, aero_jacobian


def G_matrix(u: np.ndarray, th: Theta, vb_z=None) -> np.ndarray:
    """Anomaly Jacobian G (..., 6, 4) at lambda = 1."""
    T = thrust(u, th, vb_z)  # (...,4)
    shape = T.shape[:-1]
    G = np.zeros(shape + (6, 4))
    G[..., 2, :] = -T
    brow = np.array([th.b_r, th.b_p, th.b_y])
    # torque rows: (B_rows)[r,i] * T_i
    G[..., 3:6, :] = (
        (brow[:, None] * SIGN_QUAD_X)[None] * T[..., None, :] if shape else (brow[:, None] * SIGN_QUAD_X) * T[None, :]
    )
    return G


def N_matrix(
    u: np.ndarray, th: Theta, vb_z=None, arm_length: float | None = None, aero=None, yaw_trim: bool = False, w_R=None
) -> np.ndarray:
    """Nuisance Jacobian N (..., 6, 6), columns (s-1, w_x, w_y, w_z, c_x, c_y). ``arm_length`` l [m]
    (rotor distance from centre) puts c in metres; otherwise c is in units of l/sqrt(2). ``aero`` = (vb (...,3),
    R (...,3,3) body->NED) appends the aero block (k, W_n, W_e, W_d) -> (..., 6, 10).
    ``w_R`` (R body->NED, (...,3,3)): the external force is parametrised in the WORLD
    frame (w_n, w_e, w_d), columns R^T e_j. Within a 1 s window of steady flight the body-z force and the thrust scale are
    the same column (-sum T is nearly constant), so the window solve splits a vertical misfit between them arbitrarily and
    both sit at their box bounds in most healthy windows; a world-frame force with a small w_d box (joint_solve wz_max)
    keeps the wind force where it physically acts and leaves vertical thrust deficits to s and the rotors."""
    T = thrust(u, th, vb_z)
    Tsum = T.sum(-1)
    shape = Tsum.shape
    N = np.zeros(shape + (6, 6))
    # s: thrust scale (payload)
    N[..., 2, 0] = -Tsum
    # w: external specific force (wind), body frame
    if w_R is None:
        N[..., 0, 1] = 1.0
        N[..., 1, 2] = 1.0
        N[..., 2, 3] = 1.0
    else:  # world-frame force: body components R^T w, i.e. column j = R^T e_j, N[i, 1 + j] = R[j, i]
        N[..., 0:3, 1:4] = np.swapaxes(np.asarray(w_R, float), -1, -2)
    # c: CoM displaced by c (FRD, metres) from the geometric centre where the total thrust F = -Tsum z_b
    # acts; lever arm from CoM to thrust point is -c, torque = (-c) x F = (c_y Tsum, -c_x Tsum, 0):
    #   c_x (forward) -> nose-down = negative pitch; c_y (right) -> positive roll; yaw 0.
    # Specific torque per metre of offset = Tsum * m / J = Tsum * b * sqrt(2) / l; with arm_length
    # unknown, c is expressed in units of l/sqrt(2).
    k = np.sqrt(2.0) / arm_length if arm_length else 1.0
    N[..., 4, 4] = -k * th.b_p * Tsum  # c_x -> pitch
    N[..., 3, 5] = k * th.b_r * Tsum  # c_y -> roll
    if aero is not None:
        vb, R = aero
        J = aero_jacobian(th)
        A = np.zeros(shape + (6, 4))
        A[..., 0] = np.asarray(vb, float) @ J.T  # k: aero part of y_hat
        A[..., 1:] = -np.einsum("ij,...kj->...ik", J, np.asarray(R, float))  # W: -J R^T  (R^T[j,k] = R[k,j])
        N = np.concatenate([N, A], -1)
    if yaw_trim:
        Y = np.zeros(shape + (6, 1))
        Y[..., 5, 0] = 1.0
        N = np.concatenate([N, Y], -1)
    return N


NU_NAMES = ["s", "w_x", "w_y", "w_z", "c_x", "c_y"]
NU_NAMES_AERO = NU_NAMES + ["k_aero", "W_n", "W_e", "W_d"]


def nu_names(aero: bool = False, yaw_trim: bool = False) -> list:
    return (NU_NAMES_AERO if aero else NU_NAMES) + (["n_z"] if yaw_trim else [])
