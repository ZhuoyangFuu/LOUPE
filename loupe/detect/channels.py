"""Window construction and detection channels.

Given a parsed flight table, theta, an optional learned correction g_phi(x,u) and the healthy residual
std sigma (6,), build 1 s windows (L samples, stride) and compute per window:
  nu_hat (6, or 10 with the aero block), lambda_hat (4), motor_idx, s_res, s_anom, s_P, s_nuis, and sat_frac (share
  of samples whose nominal mixer command was clipped, when the input was made saturation-aware; pipeline.apply_u_source).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..physics.phys_model import Theta, predict, thrust
from ..physics.nuisance_map import G_matrix, N_matrix, nu_names
from ..parse.ulog import quat_to_R
from ..physics.joint_solve import joint_solve
from ..physics.power import power_residual
from ..physics.fit_theta import arrays_from_table, preprocess


def residual_samples(df: pd.DataFrame, th: Theta, g_phi=None):
    """Per-sample residual r = y - y_hat(theta) - g_phi(x,u), (N,6). Applies theta's preprocessing."""
    dpre = preprocess(df, **th.pre) if th.pre else df
    vb, w, u, y = arrays_from_table(dpre)
    r = y - predict(vb, w, u, th)
    if g_phi is not None:
        r = r - g_phi(dpre)
    return r


def nuisance_columns(
    df, u, vb, th: Theta, arm_length=None, aero: bool = False, yaw_trim: bool = False, w_frame: str = "body"
):
    """Per-sample N (n,6,6), or (n,6,10) with the aero block (body airspeed + attitude from the table's quaternion), plus one
    column with the bounded yaw trim. ``w_frame`` 'world' parametrises the external force in the NED frame (N_matrix w_R).
    """
    R = quat_to_R(df[["q_w", "q_x", "q_y", "q_z"]].to_numpy(float)) if (aero or w_frame == "world") else None
    A = (vb, R) if aero else None
    return N_matrix(u, th, vb[:, 2], arm_length, aero=A, yaw_trim=yaw_trim, w_R=R if w_frame == "world" else None)


def make_windows(n: int, L: int = 100, stride: int = 50):
    starts = np.arange(0, n - L + 1, stride)
    return starts


def window_channels(
    df: pd.DataFrame,
    th: Theta,
    sigma,
    g_phi=None,
    L: int = 100,
    stride: int = 50,
    mu: float = 0.1,
    power_coef=None,
    sigma_P: float | None = None,
    nu_stats=None,
    mode: str = "joint",
    inflight_only: bool = True,
    solve_kw: dict | None = None,
    arm_length: float | None = None,
    aero: bool = False,
    yaw_trim: bool = False,
    w_frame: str = "body",
) -> pd.DataFrame:
    """Returns one row per window with t_start, t_mid, channels and estimates."""
    solve_kw = solve_kw or {}
    r = residual_samples(df, th, g_phi)
    vb, w, u, y = arrays_from_table(df, pre=th.pre)
    N_all = nuisance_columns(df, u, vb, th, arm_length, aero, yaw_trim, w_frame)
    G_all = G_matrix(u, th, vb[:, 2])
    starts = make_windows(len(df), L, stride)
    if inflight_only and "inflight" in df:
        infl = df["inflight"].to_numpy()
        starts = np.array([s for s in starts if infl[s : s + L].all()], dtype=int)
    if len(starts) == 0:
        return pd.DataFrame()
    idx = starts[:, None] + np.arange(L)[None, :]
    rw = r[idx]
    Nw = N_all[idx]
    Gw = G_all[idx]
    out = joint_solve(rw, Nw, Gw, sigma, mu=mu, mode=mode, **solve_kw)
    t = df["t"].to_numpy()
    res = {
        "t_start": t[starts],
        "t_mid": t[starts + L // 2],
        "t_end": t[starts + L - 1],
        "s_res": out["s_res"],
        "s_anom": out["s_anom"],
        "motor_idx": out["motor_idx"],
    }
    for i in range(4):
        res[f"lam_{i}"] = out["lam"][:, i]
    for i, nm in enumerate(nu_names(aero, yaw_trim)):
        res[nm] = out["nu"][:, i] + (1.0 if nm == "s" else 0.0)
    if "sat" in df:
        res["sat_frac"] = df["sat"].to_numpy(float)[idx].mean(1)
    # power channel
    if power_coef is not None and "P_elec" in df:
        T = thrust(u, th, vb[:, 2])
        rP = power_residual(df["P_elec"].to_numpy(float)[idx], T[idx], *power_coef)
        res["r_P"] = rP
        res["s_P"] = (rP / (sigma_P or 1.0)) ** 2
    # nuisance channel (reported, not alarmed on)
    if nu_stats is not None:
        mu_nu, Sinv = nu_stats
        d = out["nu"] - mu_nu
        res["s_nuis"] = np.einsum("wi,ij,wj->w", d, Sinv, d)
    return pd.DataFrame(res)


def healthy_sigma(df_list, th: Theta, g_phi=None) -> np.ndarray:
    """Row std of the healthy residual over inflight samples of several flights."""
    rs = []
    for df in df_list:
        m = df["inflight"].to_numpy() if "inflight" in df else np.ones(len(df), bool)
        rs.append(residual_samples(df[m], th, g_phi))
    return np.concatenate(rs).std(0)
