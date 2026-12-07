"""Training windows of the PINN: non-overlapping 1 s windows of the healthy in-flight part of a flight."""

from __future__ import annotations

import numpy as np

from ..data import info, load_flight
from ..physics.fit_theta import bandpass, preprocess
from ..physics.phys_model import Theta
from .residual_net import make_inputs

KEYS = ["vb", "w", "u", "y", "x", "bvb", "bw", "bu", "by"]
BAND_HZ = (0.5, 8.0)


def flight_windows(fid: str, th: Theta, L: int = 100, input_mode: str = "state"):
    """Arrays (n_windows, L, dim) of body velocity vb, rate w, motor input u, measured specific force and angular
    acceleration y, network input x, and their band-passed versions (prefix b). None if the flight is too short."""
    d = load_flight(fid)
    m = d.inflight.to_numpy() & (d.label.to_numpy() == 0)
    if np.isfinite(d.t_rel.to_numpy()).any():
        m &= d.t_rel.to_numpy() < -2.0
    if m.any():
        t0 = d.t[m].iloc[0]
        m &= d.t.to_numpy() > t0 + 2.0
    if m.sum() < L or len(d) < 400:
        return None
    dp = preprocess(d, **th.pre) if th.pre else d
    vb = dp[["vb_x", "vb_y", "vb_z"]].to_numpy(float)
    w = dp[["w_x", "w_y", "w_z"]].to_numpy(float)
    u = dp[[f"u_{i}" for i in range(4)]].to_numpy(float)
    y = dp[["fb_x", "fb_y", "fb_z", "wdot_x", "wdot_y", "wdot_z"]].to_numpy(float)
    bp = lambda a: bandpass(a, 100.0, *BAND_HZ)
    A = {
        "vb": vb,
        "w": w,
        "u": u,
        "y": y,
        "x": make_inputs(dp, input_mode),
        "bvb": bp(vb),
        "bw": bp(w),
        "bu": bp(u),
        "by": bp(y[:, 3:]),
    }
    ix = np.flatnonzero(m)
    runs = np.split(ix, np.flatnonzero(np.diff(ix) > 1) + 1)
    starts = [r[k] for r in runs for k in range(0, len(r) - L + 1, L)]
    if not starts:
        return None
    W = np.array(starts)[:, None] + np.arange(L)[None, :]
    out = {k: np.nan_to_num(v[W]).astype(np.float32) for k, v in A.items()}
    out["fid"] = np.full(len(W), fid)
    out["date"] = np.full(len(W), str(info(fid).date))
    return out
