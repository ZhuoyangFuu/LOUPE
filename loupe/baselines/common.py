"""Shared protocol of the unsupervised baselines.

Every baseline turns a 1 s window (stride 0.5 s, ending at t_end) into a scalar score. Unless it uses a fixed rule, the
score goes through the detector's statistics: conformal p-value against the calibration windows (1 s stride), z = -log p,
CUSUM (drift 1.5, hold-off 5 s), threshold = smallest grid value with at most one alarm per hour on the calibration
flights. A baseline alarm is its only verdict.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..detect.conformal import ConformalChannel
from ..detect.cusum import cusum, threshold_for_far

# 16 standardised channels: specific force, body rate, body velocity, motor commands, voltage, current, power
CH16 = [
    "fb_x",
    "fb_y",
    "fb_z",
    "w_x",
    "w_y",
    "w_z",
    "vb_x",
    "vb_y",
    "vb_z",
    "u_0",
    "u_1",
    "u_2",
    "u_3",
    "voltage_v",
    "current_a",
    "P_elec",
]


def win_idx(n, L, stride):
    st = np.arange(0, n - L + 1, stride)
    return st[:, None] + np.arange(L)[None, :]


class Standardiser:
    """Mean and std of CH16 over the healthy fit flights."""

    def __init__(self, fit_dfs):
        X = np.concatenate([d[CH16].to_numpy(np.float32) for d in fit_dfs])
        self.mu, self.sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6

    def __call__(self, d):
        return np.nan_to_num((d[CH16].to_numpy(np.float32) - self.mu) / self.sd)


class WindowScore:
    """A window score with its calibration: conformal p-value + CUSUM, or (fixed=True) a 3-sigma rule with hold-off."""

    def __init__(self, name, fn, L=100, fixed=False, drift=1.5, holdoff_s=5.0, cal_stride=100, stride=50):
        self.name, self.fn, self.L, self.fixed = name, fn, L, fixed
        self.drift, self.cal_stride, self.stride = drift, cal_stride, stride
        self.step_s = stride / 100.0
        self.hold = int(round(holdoff_s / self.step_s))
        self.info = {}

    def windows(self, df, stride):
        d = df[df.inflight].reset_index(drop=True)
        if len(d) < self.L:
            return pd.DataFrame()
        ix = win_idx(len(d), self.L, stride)
        t = d.t.to_numpy()
        return pd.DataFrame(
            {"t_start": t[ix[:, 0]], "t_mid": t[ix[:, self.L // 2]], "t_end": t[ix[:, -1]], "s": self.fn(d, ix)}
        )

    def z(self, s):
        if self.fixed:
            return (s - self.m) / self.sd
        return -np.log(np.clip(self.conf.p_value(s), 1e-300, 1.0))

    def alarms(self, z):
        if not self.fixed:
            return cusum(z, self.h, self.drift, self.hold)
        al = np.zeros(len(z), bool)
        last = -(10**9)
        for i in np.flatnonzero(z > 3.0):
            if i - last > self.hold:
                al[i] = True
                last = i
        return z.copy(), al

    def calibrate(self, cal_dfs):
        W = pd.concat([self.windows(d, self.cal_stride) for d in cal_dfs], ignore_index=True)
        s = W.s.to_numpy()
        self.m, self.sd = float(np.mean(s)), float(np.std(s) + 1e-12)
        self.conf = ConformalChannel(s)
        zs = [self.z(w.s.to_numpy()) for w in (self.windows(d, self.stride) for d in cal_dfs) if len(w)]
        self.h = 3.0 if self.fixed else threshold_for_far(zs, self.step_s, self.drift, 1.0, self.hold)[0]
        k = sum(int(self.alarms(z)[1].sum()) for z in zs)
        hrs = sum(len(z) for z in zs) * self.step_s / 3600
        self.info.update(
            n_cal_windows=len(W), cusum_cal_hours=hrs, far_cal=k / max(hrs, 1e-9), h=self.h, n_cal_dfs=len(cal_dfs)
        )

    def detect(self, df):
        W = self.windows(df, self.stride)
        if len(W) == 0:
            return W
        W["z"] = self.z(W.s.to_numpy())
        W["cusum"], W["alarm"] = self.alarms(W.z.to_numpy())
        W["verdict"] = np.where(W.alarm, "anomaly", "nominal")
        return W
