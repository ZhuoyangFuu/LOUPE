"""Rigid-body quadrotor model in specific units.

State x = (vb, w): body velocity (3) and body rates (3). Input u in [0,1]^4.
theta = (a1, a2, d_x, d_y, d_z, b_r, b_p, b_y, j_x, j_y, j_z, r_x, r_y, r_z), 14 parameters
(thrust, drag, allocation, gyroscopic terms and linear rotor-induced rate damping r).

    T_i      = a1 u_i + a2 u_i^2                    thrust per unit mass [m/s^2]
    fhat_x   = -d_x vb_x
    fhat_y   = -d_y vb_y
    fhat_z   = -(T0+T1+T2+T3) - d_z vb_z
    tau      = B_rows(b_r,b_p,b_y) @ T
    wdot_hat = tau + [j_x w_y w_z, j_y w_z w_x, j_z w_x w_y] - [r_x w_x, r_y w_y, r_z w_z] + [m_r vb_y, m_p vb_x, 0]
    y_hat    = [fhat; wdot_hat] in R^6,  y = [fb; wdot]

m_r, m_p: quasi-steady aerodynamic roll/pitch moment, linear in body airspeed (the moment the rate loop trims out in
forward flight). They are not in THETA_NAMES: they are fitted in a separate stage (fit_theta.fit_aero_moment), and 0
switches them off. The drag force -d vb and this moment form the "aero part" of y_hat; ``aero_jacobian`` gives its
derivative with respect to airspeed (used by the wind and aero-scale nuisances).

Mass and inertia never appear separately; gravity does not appear because fb is specific force.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import numpy as np

from .allocation import SIGN_QUAD_X

THETA_NAMES = ["a1", "a2", "d_x", "d_y", "d_z", "b_r", "b_p", "b_y", "j_x", "j_y", "j_z", "r_x", "r_y", "r_z"]
Y_NAMES = ["fb_x", "fb_y", "fb_z", "wdot_x", "wdot_y", "wdot_z"]


@dataclass
class Theta:
    a1: float = 20.0
    a2: float = 0.0
    d_x: float = 0.3
    d_y: float = 0.3
    d_z: float = 0.3
    b_r: float = 100.0
    b_p: float = 100.0
    b_y: float = 10.0
    j_x: float = 0.0
    j_y: float = 0.0
    j_z: float = 0.0
    r_x: float = 0.0  # rotor-induced rate damping (inflow/flapping): wdot -= r * w   [1/s]
    r_y: float = 0.0
    r_z: float = 0.0
    c_v: float = 0.0  # optional velocity-dependent thrust loss, 0 = off
    fc_hz: float = 0.0  # preprocessing stored with theta (0 = none): IMU low-pass cutoff
    u_tau_s: float = 0.0  # preprocessing: first-order lag on u
    u_fc_hz: float = 0.0  # preprocessing: same zero-phase low-pass on u as on the IMU rows (0 = none)
    m_r: float = 0.0  # aero roll moment per body y airspeed [rad/s^2 per m/s]
    m_p: float = 0.0  # aero pitch moment per body x airspeed
    yaw_jr: float = 0.0  # preprocessing: rotor-inertia yaw reaction coefficient (0 = off, see fit_theta.preprocess)

    def to_array(self) -> np.ndarray:
        return np.array([getattr(self, n) for n in THETA_NAMES], dtype=float)

    @classmethod
    def from_array(cls, arr, c_v: float = 0.0, **extra) -> "Theta":
        d = {n: float(v) for n, v in zip(THETA_NAMES, arr)}
        d["c_v"] = float(c_v)
        d.update(extra)
        return cls(**d)

    @property
    def pre(self) -> dict | None:
        p = {}
        if self.fc_hz:
            p["fc_hz"] = self.fc_hz
        if self.u_tau_s:
            p["u_tau_s"] = self.u_tau_s
        if self.u_fc_hz:
            p["u_fc_hz"] = self.u_fc_hz
        if self.yaw_jr:
            p["yaw_jr"] = self.yaw_jr
        return p or None

    def save(self, path, extra: dict | None = None):
        d = asdict(self)
        if extra:
            d.update(extra)
        with open(path, "w") as f:
            json.dump(d, f, indent=1)

    @classmethod
    def load(cls, path) -> "Theta":
        d = json.load(open(path))
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def thrust(u: np.ndarray, th: Theta, vb_z: np.ndarray | None = None) -> np.ndarray:
    """Per-motor specific thrust T (..., 4) from command u (..., 4)."""
    u = np.asarray(u, dtype=float)
    T = th.a1 * u + th.a2 * u * u
    if th.c_v and vb_z is not None:
        T = T * (1.0 - th.c_v * np.maximum(0.0, -np.asarray(vb_z))[..., None])
    return T


def predict(vb: np.ndarray, w: np.ndarray, u: np.ndarray, th: Theta) -> np.ndarray:
    """y_hat (..., 6) = [fhat (3); wdot_hat (3)]."""
    vb = np.asarray(vb, dtype=float)
    w = np.asarray(w, dtype=float)
    T = thrust(u, th, vb[..., 2])
    Tsum = T.sum(-1)
    f = np.stack([-th.d_x * vb[..., 0], -th.d_y * vb[..., 1], -Tsum - th.d_z * vb[..., 2]], -1)
    brow = np.array([th.b_r, th.b_p, th.b_y])
    tau = (T @ SIGN_QUAD_X.T) * brow
    gyro = np.stack(
        [th.j_x * w[..., 1] * w[..., 2], th.j_y * w[..., 2] * w[..., 0], th.j_z * w[..., 0] * w[..., 1]], -1
    )
    damp = -np.array([th.r_x, th.r_y, th.r_z]) * w
    aero = np.stack([th.m_r * vb[..., 1], th.m_p * vb[..., 0], np.zeros_like(vb[..., 0])], -1)
    return np.concatenate([f, tau + gyro + damp + aero], -1)


def aero_jacobian(th: Theta) -> np.ndarray:
    """(6,3) derivative of the aero part of y_hat (drag force rows, aero moment rows) w.r.t. body airspeed."""
    J = np.zeros((6, 3))
    J[0, 0], J[1, 1], J[2, 2] = -th.d_x, -th.d_y, -th.d_z
    J[3, 1], J[4, 0] = th.m_r, th.m_p
    return J


def predict_from_array(theta_arr: np.ndarray, vb, w, u, c_v: float = 0.0) -> np.ndarray:
    return predict(vb, w, u, Theta.from_array(theta_arr, c_v))


def measured(fb: np.ndarray, wdot: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(fb, float), np.asarray(wdot, float)], -1)
