"""Streaming LOUPE: the detector evaluated window by window as samples arrive.

The 100 Hz flight table arrives in chunks. The window that starts at sample s (stride 50, length 100, the offline grid)
is computed once samples up to s + 100 + lookahead are in, on a slice that starts pre_context samples before s. Every
step that touches the signals is the package's own code (input transform, preprocessing, model, nuisance and rotor
columns, box QP, conformal channels, head inputs, verdict); only the two networks run in numpy (nets.py), and the
command baseline, the head and the CUSUM keep their state between windows. A lookahead of L seconds delays every alarm
by L seconds; with 0.5 s the zero-phase filters see the same samples as offline.

Per-window compute time is recorded by stage: prep, gphi, physics, qp, pvals (conformal and head inputs), head, cusum.
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from loupe.detect.channels import nuisance_columns
from loupe.detect.conformal import ConformalChannel, fisher_combine
from loupe.detect.floor import floor_scores
from loupe.detect.pipeline import apply_u_source
from loupe.detect.verdict import verdict
from loupe.head.features import physics_features, window_extras
from loupe.physics.fit_theta import arrays_from_table, preprocess
from loupe.physics.joint_solve import joint_solve
from loupe.physics.nuisance_map import G_matrix, nu_names
from loupe.physics.phys_model import Theta, predict
from nets import GPhi, HeadStream

L_WIN = 100
STRIDE = 50
FS = 100.0
EKF_COLS = ["vel_test_ratio", "pos_test_ratio", "hgt_test_ratio", "mag_test_ratio"]
STAGES = ["prep", "gphi", "physics", "qp", "pvals", "head", "cusum"]


class Bundle:
    """Everything the detector needs for one split, from bundle/<split>/ (written by export_bundle.py)."""

    def __init__(self, d):
        D = json.load(open(os.path.join(d, "detector.json")))
        self.th = Theta(**{k: v for k, v in D["theta"].items() if k in Theta.__dataclass_fields__})
        self.sigma = np.array(D["sigma"])
        self.mu = float(D["mu"])
        self.arm = float(D["arm"])
        self.u_source, self.solve_mode, self.solve_kw = D["u_source"], D["solve_mode"], D["solve_kw"]
        self.aero, self.yaw_trim, self.w_frame = bool(D["aero"]), bool(D["yaw_trim"]), D["w_frame"]
        self.nu_names = nu_names(self.aero, self.yaw_trim)
        self.nu_mean, self.nu_Sinv = np.array(D["nu_stats"][0]), np.array(D["nu_stats"][1])
        C = np.load(os.path.join(d, "calibration.npz"))
        self.conf = {k: ConformalChannel(C[f"cal_{k}"]) for k in ("res", "anom", "nuis")}
        self.conf_head = ConformalChannel(C["cal_head"])
        self.h, self.drift, self.hold = float(D["h"]), float(D["drift"]), int(D["hold"])
        self.tau_win = int(D["tau_win"])
        self.vthr = D.get("verdict_thr")
        self.gphi = GPhi(os.path.join(d, "gphi.npz"))
        self.head_npz = os.path.join(d, "heads.npz")
        self.meta = D


class LoupeStream:
    """One flight. push(chunk) appends rows and returns the window records completed by this chunk."""

    def __init__(self, B: Bundle, lookahead_s: float = 0.5, pre_context_s: float = 10.0, timing: bool = True):
        self.B = B
        self.la = int(round(lookahead_s * FS))
        self.pre = int(round(pre_context_s * FS))
        self.timing = timing
        self.head = HeadStream(B.head_npz)
        self.n = 0
        self.next_s = 0
        self.c = 0.0
        self.wait = 0
        self.bt = None
        self.bm = None
        self.sat_hist = []
        self.df = None
        self.base = 0  # sample index of the first row kept in self.df

    def push(self, chunk, final=False):
        chunk = chunk.reset_index(drop=True)
        self.df = chunk if self.df is None else pd.concat([self.df, chunk], ignore_index=True)
        self.n += len(chunk)
        keep_from = max(0, self.next_s - self.pre - 2 * STRIDE)  # rows no future window needs
        if keep_from > self.base:
            self.df = self.df.iloc[keep_from - self.base :].reset_index(drop=True)
            self.base = keep_from
        done = []
        while self.next_s + L_WIN <= self.n and (final or self.next_s + L_WIN + self.la <= self.n):
            r = self._window(self.next_s)
            if r is not None:
                done.append(r)
            self.next_s += STRIDE
        return done

    def finish(self):
        return self.push(self.df.iloc[0:0], final=True)

    def _cmd_step(self, u):
        """Command features of one window (loupe.head.features.cmd_features with its baseline kept as state)."""
        m = u.mean()
        tr = u - m
        if self.bt is None:
            self.bt, self.bm = tr.copy(), float(m)
        shift, col = tr - self.bt, m - self.bm
        a = 1.0 / self.B.tau_win
        self.bt = (1 - a) * self.bt + a * tr
        self.bm = (1 - a) * self.bm + a * m
        return np.concatenate([-np.sort(-np.abs(tr)) * 10, -np.sort(-np.abs(shift)) * 10, [col * 10]]).astype(
            np.float32
        )

    def _window(self, s):
        B, T = self.B, {}
        t0 = time.perf_counter()
        a, b = max(0, s - self.pre), min(self.n, s + L_WIN + self.la)
        sl = self.df.iloc[a - self.base : b - self.base].reset_index(drop=True)
        i0 = s - a
        ix = np.arange(i0, i0 + L_WIN)
        if not sl["inflight"].to_numpy()[ix].all():  # as offline: only windows fully in flight
            return None
        dtx = apply_u_source(sl, B.u_source)
        dpre = preprocess(dtx, **B.th.pre) if B.th.pre else dtx
        vb, w, u, y = arrays_from_table(dpre)
        t1 = time.perf_counter()
        g = B.gphi(dpre.iloc[ix])
        t2 = time.perf_counter()
        r = y[ix] - predict(vb[ix], w[ix], u[ix], B.th) - g
        N = nuisance_columns(
            dtx.iloc[ix].reset_index(drop=True), u[ix], vb[ix], B.th, B.arm, B.aero, B.yaw_trim, B.w_frame
        )
        G = G_matrix(u[ix], B.th, vb[ix, 2])
        t3 = time.perf_counter()
        o = joint_solve(r[None], N[None], G[None], B.sigma, mu=B.mu, mode=B.solve_mode, **B.solve_kw)
        t4 = time.perf_counter()
        t = sl["t"].to_numpy()
        rec = {
            "t_start": t[i0],
            "t_mid": t[i0 + L_WIN // 2],
            "t_end": t[i0 + L_WIN - 1],
            "s_res": float(o["s_res"][0]),
            "s_anom": float(o["s_anom"][0]),
            "motor_idx": int(o["motor_idx"][0]),
        }
        for i in range(4):
            rec[f"lam_{i}"] = float(o["lam"][0, i])
        for i, nm in enumerate(B.nu_names):
            rec[nm] = float(o["nu"][0, i]) + (1.0 if nm == "s" else 0.0)
        rec["sat_frac"] = float(dtx["sat"].to_numpy(float)[ix].mean()) if "sat" in dtx else 0.0
        dn = o["nu"][0] - B.nu_mean
        rec["s_nuis"] = float(dn @ B.nu_Sinv @ dn)
        scores = {"res": rec["s_res"], "anom": float(floor_scores([rec["s_anom"]])[0]), "nuis": rec["s_nuis"]}
        for k, v in scores.items():
            rec[f"p_{k}"] = float(B.conf[k].p_value([v])[0])
        if set(EKF_COLS) <= set(sl.columns):
            m = (t >= rec["t_start"]) & (t <= rec["t_end"])
            e = sl[EKF_COLS].max(1).to_numpy()[m]
            rec["ekf_ratio_max"] = float(np.nanmax(e)) if m.any() and np.isfinite(e).any() else np.nan
        Wr = window_extras(pd.DataFrame([rec]), sl).iloc[0]  # state and raw summaries of the window
        rec.update({k: float(Wr[k]) for k in ("speed", "tilt", "rate", "u_mean", "u_spread", "u_rate")})
        x = np.concatenate(
            [
                physics_features(pd.DataFrame([rec]))[0],
                self._cmd_step(np.array([Wr[f"raw_mean_u_{i}"] for i in range(4)], float)),
            ]
        )
        t5 = time.perf_counter()
        rec["head_logit"], _ = self.head.step(x)
        t6 = time.perf_counter()
        rec["p_head"] = float(B.conf_head.p_value([rec["head_logit"]])[0])
        _, pc = fisher_combine([[rec["p_head"]], [rec["p_anom"]]])
        z = float(-np.log(np.clip(pc[0], 1e-300, 1)))
        rec["z"] = z
        if self.wait > 0:
            self.wait -= 1
            self.c = 0.0
            alarm = False
        else:
            self.c = max(0.0, self.c + z - B.drift)
            alarm = self.c > B.h
            if alarm:
                self.wait = B.hold
                self.c = 0.0
        rec["cusum"], rec["alarm"] = self.c, bool(alarm)
        self.sat_hist = (self.sat_hist + [rec["sat_frac"]])[-max(B.hold, 1) :]
        rec["sat_flag"] = bool(alarm and max(self.sat_hist) > 0)
        ekf = np.array([rec["ekf_ratio_max"]]) if "ekf_ratio_max" in rec else None
        rec["verdict"] = str(
            verdict(
                np.array([alarm]),
                np.array([rec["p_head"]]),
                np.array([rec["p_res"]]),
                np.array([rec["p_nuis"]]),
                ekf,
                None,
            )[0]
        )
        T.update(
            prep=t1 - t0,
            gphi=t2 - t1,
            physics=t3 - t2,
            qp=t4 - t3,
            pvals=t5 - t4,
            head=t6 - t5,
            cusum=time.perf_counter() - t6,
        )
        rec["avail_t"] = float(t[min(len(t) - 1, b - a - 1)])
        if self.timing:
            for k in STAGES:
                rec[f"ms_{k}"] = T[k] * 1e3
            rec["ms_total"] = sum(T.values()) * 1e3
        return rec


def run_flight(B, df, lookahead_s=0.5, pre_context_s=10.0, chunk=STRIDE, timing=True):
    """Replays one flight table in chunks of `chunk` samples, as fast as possible. Returns the window table."""
    S = LoupeStream(B, lookahead_s, pre_context_s, timing)
    out = []
    for i in range(0, len(df), chunk):
        out += S.push(df.iloc[i : i + chunk])
    out += S.finish()
    return pd.DataFrame(out)
