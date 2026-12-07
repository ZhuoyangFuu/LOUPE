"""Calibrate and run the window detector on parsed flights: residual scale sigma, sparsity weight mu, conformal
channels, CUSUM threshold, and per-window detection with verdicts."""

from __future__ import annotations

import json, os
import numpy as np, pandas as pd
import yaml

from ..physics.phys_model import Theta, thrust
from ..physics.power import fit_power
from ..physics.joint_solve import select_mu
from ..physics.nuisance_map import G_matrix, nu_names
from ..physics.fit_theta import arrays_from_table
from .channels import window_channels, residual_samples, nuisance_columns
from .conformal import ConformalChannel, fisher_combine, weighted_exp_combine
from .cusum import cusum, threshold_for_far
from .floor import floor_scores
from .verdict import verdict as _verdict

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "configs")
SCORE_COLUMN = {"res": "s_res", "anom": "s_anom", "power": "s_P", "nuis": "s_nuis"}


def load_configs():
    """Model and detector settings of configs/model.yaml and configs/detector.yaml."""
    cfg_m = yaml.safe_load(open(os.path.join(CONFIG_DIR, "model.yaml")))
    cfg_d = yaml.safe_load(open(os.path.join(CONFIG_DIR, "detector.yaml")))
    return cfg_m, cfg_d


def _scores(W, k):
    """Window scores of channel k; rotor scores are floored (see detect/floor.py)."""
    s = W[SCORE_COLUMN[k]].to_numpy()
    return floor_scores(s) if k == "anom" else s


def apply_u_source(df: pd.DataFrame, mode: str = "mixer", sat_eps: float = 0.002, dilate: int = 10) -> pd.DataFrame:
    """Motor command u used by the model.

    mixer: u = nominal quad-X mixer of the controller demand. sat (saturation-aware): where the nominal mixer is clipped
    (any motor <= eps or >= 1 - eps, dilated by ``dilate`` samples) the autopilot desaturates and the motors receive a
    different command, so u is taken from the logged motor output there (logged before the RflyMAD fault injection,
    so a rotor fault stays visible); adds a boolean column ``sat``.
    """
    if mode == "mixer":
        return df
    if mode != "sat":
        raise ValueError(mode)
    d = df.copy()
    U = d[[f"u_{i}" for i in range(4)]].to_numpy(float).copy()
    P = d[[f"u_pwm_{i}" for i in range(4)]].to_numpy(float)
    sat = ((U <= sat_eps) | (U >= 1 - sat_eps)).any(1) & np.isfinite(P).all(1)
    if dilate and sat.any():
        sat = np.convolve(sat.astype(float), np.ones(2 * dilate + 1), mode="same") > 0
        sat &= np.isfinite(P).all(1)
    U[sat] = P[sat]
    for i in range(4):
        d[f"u_{i}"] = U[:, i]
    d["sat"] = sat
    return d


def healthy_part(df: pd.DataFrame, margin: float = 2.0, skip_takeoff: float = 2.0) -> pd.DataFrame:
    """In-flight samples with label 0, ending ``margin`` s before a fault onset and starting ``skip_takeoff`` s after
    the first healthy in-flight sample."""
    m = df.inflight.to_numpy() & (df.label.to_numpy() == 0)
    if np.isfinite(df.t_rel.to_numpy()).any():
        m &= df.t_rel.to_numpy() < -margin
    if m.any():
        t0 = df.t[m].iloc[0]
        m &= df.t.to_numpy() > t0 + skip_takeoff
    return df[m].reset_index(drop=True)


class Detector:
    """State: theta, g_phi (callable or None), sigma, mu, power model, conformal channels, CUSUM h."""

    def __init__(
        self,
        theta: Theta,
        g_phi=None,
        cfg_m=None,
        cfg_d=None,
        arm_length=None,
        u_source: str = "mixer",
        solve_mode: str = "joint",
    ):
        self.th = theta
        self.g = g_phi
        self.cfg_m = cfg_m or {}
        self.cfg_d = cfg_d or {}
        self.u_source = u_source
        self.solve_mode = solve_mode
        js = self.cfg_m.get("joint_solve", {})
        self.L = js.get("window", 100)
        self.stride = js.get("stride", 50)
        self.mu_grid = js.get("mu_grid", [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100])
        self.p99_max = js.get("delta_healthy_p99_max", 0.05)
        self.arm = arm_length
        self.aero = bool(js.get("aero", False))
        self.yaw_trim = float(js.get("yaw_max", 0) or 0) > 0
        self.nu_names = nu_names(self.aero, self.yaw_trim)
        self.w_frame = js.get("w_frame", "body")  # 'world' = external force in the NED frame, see N_matrix
        self.channels = list(self.cfg_d.get("channels", ["res", "anom", "power"]))
        self.cal_stride = int(self.cfg_d.get("cal_stride_s", 1.0) * 100)
        self.eval_stride = int(self.cfg_d.get("eval_stride_s", 0.5) * 100)
        self.cus = self.cfg_d.get("cusum", {"drift": 1.5, "target_far_per_hour": 1.0, "holdoff_s": 5.0})
        self.vthr = self.cfg_d.get("verdict", None)
        # channels whose p-values drive the CUSUM (None = all); the other channels still enter the verdict
        self.alarm_channels = list(self.cfg_d["alarm_channels"]) if self.cfg_d.get("alarm_channels") else None
        # weight of the residual channel in the CUSUM increment (conformal.weighted_exp_combine); None = Fisher combination
        self.res_weight = None if self.cfg_d.get("res_weight") is None else float(self.cfg_d["res_weight"])
        self.sigma = None
        self.mu = None
        self.power = None
        self.sigma_P = None
        self.conf = {}
        self.h = None
        self.nu_stats = None
        self.info = {}

    def th_for(self, df):
        return self.th[int(df.airframe_mm.iloc[0])] if isinstance(self.th, dict) else self.th

    def arm_for(self, df):
        return self.arm[int(df.airframe_mm.iloc[0])] if isinstance(self.arm, dict) else self.arm

    def tx(self, df):
        """Input transform (apply_u_source): mixer or sat (saturation-aware)."""
        return apply_u_source(df, self.u_source)

    # ---------- calibration ----------
    def fit_sigma(self, healthy_dfs, mode: str = "raw", win: int = 100):
        """Row std of the healthy residual. mode 'raw': plain std. mode 'highpass': std after removing a centred moving
        average of ``win`` samples per flight, i.e. the within-window noise floor that the window solve faces once the
        nuisance block has absorbed the slow part (steady CoM trim, aero moments)."""
        rs = []
        for d in healthy_dfs:
            r = residual_samples(self.tx(d), self.th_for(d), self.g)
            if mode == "highpass" and len(r) > win:
                k = np.ones(win) / win
                r = r - np.stack([np.convolve(r[:, j], k, mode="same") for j in range(r.shape[1])], 1)
            rs.append(r)
        self.sigma = np.concatenate(rs).std(0)
        self.info["sigma_mode"] = mode
        return self.sigma

    def fit_power_model(self, healthy_dfs):
        P = np.concatenate([d.P_elec.to_numpy(float) for d in healthy_dfs])
        vb, w, u, _ = [
            np.concatenate(x) for x in zip(*[arrays_from_table(d, pre=self.th_for(d).pre) for d in healthy_dfs])
        ]
        th0 = self.th_for(healthy_dfs[0])
        c0, c1, sP = fit_power(P, thrust(u, th0, vb[:, 2]))
        self.power = (c0, c1)
        self.sigma_P = sP
        return self.power

    def select_mu(self, cal_dfs):
        r_l, N_l, G_l = [], [], []
        for d in cal_dfs:
            th = self.th_for(d)
            d = self.tx(d)
            r = residual_samples(d, th, self.g)
            vb, w, u, _ = arrays_from_table(d, pre=th.pre)
            st = np.arange(0, len(d) - self.L + 1, self.cal_stride)
            if len(st) == 0:
                continue
            ix = st[:, None] + np.arange(self.L)
            r_l.append(r[ix])
            N_l.append(nuisance_columns(d, u, vb, th, self.arm_for(d), self.aero, self.yaw_trim, self.w_frame)[ix])
            G_l.append(G_matrix(u, th, vb[:, 2])[ix])
        self.mu, stats = select_mu(
            np.concatenate(r_l),
            np.concatenate(N_l),
            np.concatenate(G_l),
            self.sigma,
            mu_grid=self.mu_grid,
            p99_max=self.p99_max,
            mode=self.solve_mode,
            **self._solve_kw(),
        )
        self.info["mu_stats"] = stats
        return self.mu

    def _solve_kw(self):
        js = self.cfg_m.get("joint_solve", {})
        kw = {k: js[k] for k in ("s_bounds", "w_max", "c_max", "wz_max") if k in js and js[k] is not None}
        if self.aero:
            kw.update(k_max=float(js.get("k_max", 0.5)), wind_max=float(js.get("wind_max", 10.0)))
        if self.yaw_trim:
            kw.update(yaw_max=float(js["yaw_max"]))
        if js.get("nu_prior_weight", 0) > 0:
            kw["nu_prior_weight"] = float(js["nu_prior_weight"])
            kw["nu_prior_scale"] = [float(v) for v in js.get("nu_prior_scale", [0.3, 3, 3, 3, 0.05, 0.05])]
        return kw

    def windows(self, df, stride=None, inflight_only=True):
        return window_channels(
            self.tx(df),
            self.th_for(df),
            self.sigma,
            self.g,
            L=self.L,
            stride=stride or self.eval_stride,
            mu=self.mu,
            power_coef=self.power if "power" in self.channels else None,
            sigma_P=self.sigma_P,
            arm_length=self.arm_for(df),
            nu_stats=self.nu_stats,
            inflight_only=inflight_only,
            solve_kw=self._solve_kw(),
            mode=self.solve_mode,
            aero=self.aero,
            yaw_trim=self.yaw_trim,
            w_frame=self.w_frame,
        )

    def calibrate_conformal(self, cal_dfs):
        W = pd.concat([self.windows(d, self.cal_stride) for d in cal_dfs], ignore_index=True)
        nu = W[self.nu_names].to_numpy().copy()
        nu[:, 0] -= 1.0
        n = nu.shape[1]
        self.nu_stats = (nu.mean(0), np.linalg.inv(np.cov(nu.T) + 1e-9 * np.eye(n)))
        W = pd.concat([self.windows(d, self.cal_stride) for d in cal_dfs], ignore_index=True)
        self.conf = {k: ConformalChannel(_scores(W, k)) for k in self.channels + ["nuis"] if SCORE_COLUMN[k] in W}
        self.info["n_cal_windows"] = int(len(W))
        self.info["cal_s_anom_p99"] = float(np.percentile(W.s_anom, 99))
        self.info["cal_dlam_p99"] = float(
            max(np.percentile(1 - W[[f"lam_{i}" for i in range(4)]].to_numpy().ravel(), 99), 0.01)
        )  # multi-motor isolation threshold
        return W

    def pvalues(self, W):
        ps = []
        for k, c in self.conf.items():
            W[f"p_{k}"] = c.p_value(_scores(W, k))
            if k != "nuis" and (self.alarm_channels is None or k in self.alarm_channels):
                ps.append(W[f"p_{k}"].to_numpy())
        if self.res_weight is not None and "p_res" in W and "p_anom" in W:
            W["z"], W["p_comb"] = weighted_exp_combine(W["p_anom"].to_numpy(), W["p_res"].to_numpy(), self.res_weight)
            return W
        S, pc = fisher_combine(ps)
        W["p_comb"] = pc
        W["z"] = -np.log(np.clip(pc, 1e-300, 1.0))
        return W

    def calibrate_cusum(self, cusum_cal_dfs):
        step_s = self.eval_stride / 100.0
        hold = int(round(self.cus["holdoff_s"] / step_s))
        zs = [self.pvalues(self.windows(d))["z"].to_numpy() for d in cusum_cal_dfs]
        zs = [z for z in zs if len(z) > 0]
        self.h, far = threshold_for_far(zs, step_s, self.cus["drift"], self.cus["target_far_per_hour"], hold)
        self.info["cusum_cal_hours"] = sum(len(z) for z in zs) * step_s / 3600
        self.info["far_cal"] = far
        return self.h

    # ---------- detection ----------
    def detect(self, df):
        W = self.windows(df)
        if len(W) == 0:
            return W
        W = self.pvalues(W)
        step_s = self.eval_stride / 100.0
        hold = int(round(self.cus["holdoff_s"] / step_s))
        C, al = cusum(W["z"].to_numpy(), self.h, self.cus["drift"], hold)
        W["cusum"] = C
        W["alarm"] = al
        ekf = None
        if {"vel_test_ratio", "pos_test_ratio", "hgt_test_ratio", "mag_test_ratio"} <= set(df.columns):
            t = df.t.to_numpy()
            e = df[["vel_test_ratio", "pos_test_ratio", "hgt_test_ratio", "mag_test_ratio"]].max(1).to_numpy()
            ekf = np.array(
                [
                    np.nanmax(e[(t >= a) & (t <= b)]) if ((t >= a) & (t <= b)).any() else np.nan
                    for a, b in zip(W.t_start, W.t_end)
                ]
            )
            W["ekf_ratio_max"] = ekf
        W["verdict"] = _verdict(
            al,
            W["p_anom"] if "p_anom" in W else np.ones(len(W)),
            W["p_res"] if "p_res" in W else np.ones(len(W)),
            W.get("p_nuis"),
            ekf,
            self.vthr,
        )
        if "sat_frac" in W:
            # saturation flag on alarms raised while a motor command was clipped in the last holdoff span (loss of
            # control authority). It sits next to the verdict and never replaces it: real rotor faults saturate the
            # vehicle too.
            recent = W["sat_frac"].rolling(max(hold, 1), min_periods=1).max().to_numpy() > 0
            W["sat_flag"] = al.astype(bool) & recent
        return W

    def save(self, path):
        d = {
            "theta": (
                {str(k): v.__dict__ for k, v in self.th.items()} if isinstance(self.th, dict) else self.th.__dict__
            ),
            "sigma": None if self.sigma is None else self.sigma.tolist(),
            "mu": self.mu,
            "power": self.power,
            "sigma_P": self.sigma_P,
            "h": self.h,
            "channels": self.channels,
            "arm": self.arm,
            "info": self.info,
            "u_source": self.u_source,
            "solve_mode": self.solve_mode,
            "aero": self.aero,
            "alarm_channels": self.alarm_channels,
            "res_weight": self.res_weight,
            "cal_scores": {k: c.cal.tolist() for k, c in self.conf.items()},
            "nu_stats": None if self.nu_stats is None else [self.nu_stats[0].tolist(), self.nu_stats[1].tolist()],
        }
        json.dump(d, open(path, "w"))

    @classmethod
    def load(cls, detector_dir, with_network=True):
        """Rebuilds a calibrated detector from <detector_dir>/detector.json. Network paths are stored relative to the
        detector directory."""
        d = json.load(open(os.path.join(detector_dir, "detector.json")))
        cfg_m, cfg_d = load_configs()
        cfg_d.update(channels=d["channels"], alarm_channels=d.get("alarm_channels"), res_weight=d.get("res_weight"))
        cfg_m["joint_solve"].update(d["info"].get("joint_solve_bounds", {}))
        cfg_m["joint_solve"].update(d["info"].get("joint_solve_prior") or {})
        mk = lambda t: Theta(**{k: v for k, v in t.items() if k in Theta.__dataclass_fields__})
        th = mk(d["theta"]) if "a1" in d["theta"] else {int(k): mk(v) for k, v in d["theta"].items()}
        arm = {int(k): v for k, v in d["arm"].items()} if isinstance(d["arm"], dict) else d["arm"]
        g = None
        if with_network and d["info"].get("gphi"):
            from ..learn.residual_net import load_gphi

            g = load_gphi(resolve(d["info"]["gphi"], detector_dir)).as_callable()
        det = cls(
            th,
            g,
            cfg_m,
            cfg_d,
            arm_length=arm,
            u_source=d.get("u_source", "mixer"),
            solve_mode=d.get("solve_mode", "joint"),
        )
        det.sigma = np.array(d["sigma"])
        det.mu = d["mu"]
        det.h = d["h"]
        det.power = tuple(d["power"]) if d["power"] else None
        det.sigma_P = d["sigma_P"]
        det.conf = {
            k: ConformalChannel(floor_scores(v) if k == "anom" else np.array(v)) for k, v in d["cal_scores"].items()
        }
        if d["nu_stats"]:
            det.nu_stats = (np.array(d["nu_stats"][0]), np.array(d["nu_stats"][1]))
        det.info = d["info"]
        return det


def resolve(path, base):
    """A path stored in a run directory: absolute, relative to the run directory, or relative to the working directory."""
    if os.path.isabs(path):
        return path
    p = os.path.join(base, path)
    return p if os.path.exists(p) else path
