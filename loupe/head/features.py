"""Window inputs of the evidence head.

The head reads, for every 1 s window of a flight, 27 numbers:

    0-11   physics evidence of the window detector: -log p of the rotor, residual and nuisance channels, the four
           sorted rotor-effectiveness losses, thrust scale s, external force and centre-of-gravity offset, saturation
    12-17  state summary: speed, tilt, body rate, collective command, motor spread, collective rate
    18-26  closed-loop command features: sorted |motor trim|, sorted |trim - slow baseline|, collective - baseline

All inputs use fixed physical scales, the same on every vehicle; the conformal p-values are normalised per detector by
construction. The raw window summaries (mean and std of the logged signals) are kept as well: they feed the command
features and the raw-signal baseline head.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..parse.ulog import quat_to_R

N_PHYSICS = 12
N_STATE = 6
N_CMD = 9
N_INPUTS = N_PHYSICS + N_STATE + N_CMD
INPUT_NAMES = (
    ["z_anom", "z_res", "z_nuis", "loss_1", "loss_2", "loss_3", "loss_4", "s", "abs_s", "w_xy", "c_xy", "sat"]
    + ["speed", "tilt", "rate", "u_mean", "u_spread", "u_rate"]
    + [f"trim_{i}" for i in range(4)]
    + [f"trim_shift_{i}" for i in range(4)]
    + ["collective_shift"]
)

RAW_SIGNALS = (
    [f"fb_{c}" for c in "xyz"] + [f"w_{c}" for c in "xyz"] + [f"u_{i}" for i in range(4)] + [f"vb_{c}" for c in "xyz"]
)
RAW_COLUMNS = [f"raw_mean_{s}" for s in RAW_SIGNALS] + [f"raw_std_{s}" for s in RAW_SIGNALS] + ["raw_voltage"]
U_MEAN_COLUMNS = [f"raw_mean_u_{i}" for i in range(4)]
WINDOW = 100  # samples per window (1 s at 100 Hz)


def window_index(t, t_start, L=WINDOW):
    i0 = np.minimum(np.searchsorted(t, t_start), len(t) - L)
    return i0[:, None] + np.arange(L)


def state_summary(df: pd.DataFrame, W: pd.DataFrame) -> dict:
    """Window means of speed [m/s], tilt [rad], body rate [rad/s], collective command, motor spread and
    |d collective / dt| [1/s]. Commanded and measured state only."""
    ix = window_index(df.t.to_numpy(), W.t_start.to_numpy())
    vb = np.nan_to_num(df[["vb_x", "vb_y", "vb_z"]].to_numpy(float))
    w = np.nan_to_num(df[["w_x", "w_y", "w_z"]].to_numpy(float))
    u = np.nan_to_num(df[[f"u_{i}" for i in range(4)]].to_numpy(float))
    R33 = quat_to_R(df[["q_w", "q_x", "q_y", "q_z"]].to_numpy(float))[:, 2, 2]
    um = u.mean(1)
    return {
        "speed": np.linalg.norm(vb, axis=1)[ix].mean(1),
        "tilt": np.arccos(np.clip(R33, -1, 1))[ix].mean(1),
        "rate": np.linalg.norm(w, axis=1)[ix].mean(1),
        "u_mean": um[ix].mean(1),
        "u_spread": (u.max(1) - u.min(1))[ix].mean(1),
        "u_rate": np.abs(np.gradient(um) * 100.0)[ix].mean(1),
    }


def raw_summaries(df: pd.DataFrame, W: pd.DataFrame) -> np.ndarray:
    """(n windows, 27): window mean and std of RAW_SIGNALS and the mean battery voltage."""
    ix = window_index(df.t.to_numpy(), W.t_start.to_numpy())
    A = np.nan_to_num(df[RAW_SIGNALS].to_numpy(float))[ix]
    v = np.nan_to_num(df.voltage_v.to_numpy(float))[ix].mean(1)
    return np.column_stack([A.mean(1), A.std(1), v]).astype(np.float32)


def window_extras(W: pd.DataFrame, df: pd.DataFrame, df_state: pd.DataFrame | None = None) -> pd.DataFrame:
    """State summary and raw summaries of the windows W of one flight, as columns added to W. The raw summaries come
    from the whole flight table df; the state summary from df_state when the windows were cut from a part of it."""
    W = W.copy()
    for k, v in state_summary(df if df_state is None else df_state, W).items():
        W[k] = v
    W[RAW_COLUMNS] = raw_summaries(df, W)
    return W


def physics_features(W: pd.DataFrame) -> np.ndarray:
    """Inputs 0-17 of a window table (physics evidence and state summary)."""
    z = lambda c: np.minimum(-np.log(np.clip(W[c].to_numpy(float), 1e-6, 1)), 12.0) / 10.0
    loss = np.sort(np.clip(1 - W[[f"lam_{i}" for i in range(4)]].to_numpy(float), 0, 1), 1)[:, ::-1]
    s = W.s.to_numpy(float) - 1
    return np.column_stack(
        [
            z("p_anom"),
            z("p_res"),
            z("p_nuis"),
            loss,
            s / 0.25,
            np.abs(s) / 0.25,
            np.hypot(W.w_x, W.w_y) / 3.0,
            np.hypot(W.c_x, W.c_y) / 0.05,
            W.sat_frac,
            W.speed / 5.0,
            W.tilt / 0.5,
            W.rate / 1.0,
            W.u_mean,
            W.u_spread,
            W.u_rate,
        ]
    ).astype(np.float32)


def cmd_features(u: np.ndarray, tau_win: int = 40) -> np.ndarray:
    """(n, 9) closed-loop command features of one flight from its window-mean motor commands u (n, 4).

    Trim = motor command minus the collective. The baseline is a causal exponential average over earlier windows
    (tau_win = 40 windows = 20 s), so a window never sees its future; sorting removes the motor index. Scaled x 10.
    """
    u = np.asarray(u, float)
    m = u.mean(1, keepdims=True)
    tr = u - m
    a = 1.0 / tau_win
    bt = tr[0].copy()
    bm = float(m[0, 0])
    shift = np.zeros_like(tr)
    col = np.zeros(len(u))
    for i in range(len(u)):
        shift[i] = tr[i] - bt
        col[i] = m[i, 0] - bm
        bt = (1 - a) * bt + a * tr[i]
        bm = (1 - a) * bm + a * m[i, 0]
    return np.column_stack([-np.sort(-np.abs(tr), 1) * 10, -np.sort(-np.abs(shift), 1) * 10, col * 10]).astype(
        np.float32
    )


def head_inputs(W: pd.DataFrame, tau_win: int = 40) -> np.ndarray:
    """All 27 inputs of the windows of ONE flight (rows in time order)."""
    return np.hstack([physics_features(W), cmd_features(W[U_MEAN_COLUMNS].to_numpy(), tau_win)])
