"""ULog -> uniform 100 Hz flight table.

Handles two PX4 firmware generations:
  * legacy (<= v1.13): ``actuator_controls_0.control[0..3]`` = (roll, pitch, yaw, thrust) demand,
    ``actuator_outputs`` instance 0 = PWM in microseconds (or [0,1] in SITL).
  * control-allocation (>= v1.14): ``vehicle_torque_setpoint.xyz`` + ``vehicle_thrust_setpoint.xyz``
    give the same 4-vector (thrust demand = -xyz[2]); ``actuator_motors.control[0..3]`` in [0,1].

Output columns (float32 unless noted), one row per 10 ms:
  t (s, from first sensor_combined sample), fb_x..z, w_x..z, q_w..q_z, vx,vy,vz,x,y,z,
  ctrl_0..3, pwm_0..3 (raw), u_pwm_0..3 (normalized [0,1]), u_0..3 (nominal quad_x mixer),
  vb_x..z, wdot_x..z, voltage_v, current_a, P_elec, vel_test_ratio, pos_test_ratio,
  hgt_test_ratio, mag_test_ratio, esc_rpm_0..3 (if present), armed (bool), inflight (bool)

All discovered facts about the file (topics, rates, params, conventions) go into ``meta``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyulog import ULog
from scipy.signal import savgol_filter

from ..physics.allocation import mixer_command

PARAMS_OF_INTEREST = [
    "PWM_MIN",
    "PWM_MAX",
    "THR_MDL_FAC",
    "MPC_THR_HOVER",
    "MC_ROLLRATE_P",
    "MC_PITCHRATE_P",
    "MC_YAWRATE_P",
    "SYS_AUTOSTART",
    "MAV_TYPE",
    "CA_ROTOR_COUNT",
    "CA_AIRFRAME",
    "MPC_MANTHR_MIN",
    "MPC_THR_MIN",
    "MPC_THR_MAX",
    "PWM_MAIN_MIN",
    "PWM_MAIN_MAX",
    "BAT_N_CELLS",
    "BAT1_N_CELLS",
]


class ParseError(RuntimeError):
    pass


def _get(u: ULog, name: str, multi_id: int = 0):
    for d in u.data_list:
        if d.name == name and d.multi_id == multi_id:
            return d
    return None


def _has(u: ULog, name: str) -> bool:
    return any(d.name == name for d in u.data_list)


def _interp_lin(tg, t, y):
    """Linear interpolation, constant beyond the ends."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if len(t) == 1:
        return np.full_like(tg, y[0])
    return np.interp(tg, t, y)


def _interp_zoh(tg, t, y):
    """Zero-order hold (previous sample), first value before the first sample."""
    t = np.asarray(t, float)
    y = np.asarray(y)
    idx = np.searchsorted(t, tg, side="right") - 1
    idx = np.clip(idx, 0, len(t) - 1)
    return y[idx]


def _resample(tg, t, y, antialias_hz=0.0, fs=100.0, zoh=False, info=None, name=""):
    """Sample one topic column onto the grid tg. Legacy (antialias_hz = 0): point sampling, linear or zero-order hold.
    With antialias_hz > 0 and a topic logged faster than the grid: resample to a uniform
    grid at the native rate, zero-phase 4th-order Butterworth low-pass at antialias_hz, then sample linearly. Point
    sampling the 191-222 Hz real sensor_combined at 100 Hz folded the rotor vibration (78-88 Hz) into 0.5-20 Hz and
    inflated the 0.5-8 Hz accelerometer power 1.7-5x. Slower topics (SIL controls at 20 Hz) keep the legacy path."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    fsn = 1.0 / np.median(np.diff(t)) if len(t) > 2 else 0.0
    if antialias_hz <= 0 or fsn <= 1.05 * fs or not np.isfinite(y).all() or len(t) < 64:
        return _interp_zoh(tg, t, y) if zoh else _interp_lin(tg, t, y)
    from scipy.signal import butter, sosfiltfilt

    tn = np.arange(t[0], t[-1], 1.0 / fsn)
    yn = sosfiltfilt(butter(4, antialias_hz, fs=fsn, output="sos"), np.interp(tn, t, y))
    if info is not None and name:
        info[name] = round(float(fsn), 1)
    return _interp_lin(tg, tn, yn)


def _ts(d):
    return d.data["timestamp"].astype(np.float64) * 1e-6


def _dedup(t, cols):
    """Make timestamps strictly increasing (ULog can repeat a timestamp)."""
    keep = np.concatenate([[True], np.diff(t) > 0])
    return t[keep], [c[keep] for c in cols]


def quat_to_R(q):
    """Rotation matrices (N,3,3), body -> NED, from Hamilton quaternions (N,4) = [w,x,y,z]."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def inflight_mask(
    armed: np.ndarray,
    u_mean: np.ndarray,
    z: np.ndarray,
    fs: float = 100.0,
    min_u: float = 0.2,
    min_height_m: float = 1.5,
    max_gap_s: float = 3.0,
) -> np.ndarray:
    """Airborne mask. "Armed and mean u > 0.2" alone drops airborne samples whenever the throttle is low: aggressive
    descents (0.1-2 s dips in velocity/acce flights) and every post-injection sample of the SIL mass-loss flights (hover
    u 0.27 -> 0.15). Rule: armed and (mean u > min_u or more than min_height_m above the take-off altitude), then gaps of
    at most max_gap_s closed while armed."""
    a = np.asarray(armed, bool)
    u_mean = np.asarray(u_mean, float)
    z = np.asarray(z, float)
    m = a & (u_mean > min_u)
    if a.any() and np.isfinite(z).any():
        i0 = int(np.argmax(a))
        z0 = np.nanmedian(z[i0 : i0 + int(fs)]) if np.isfinite(z[i0 : i0 + int(fs)]).any() else np.nan
        if np.isfinite(z0):
            m |= a & np.nan_to_num(z0 - z > min_height_m, nan=False)  # NED: up is -z
    if not m.any():
        return m
    edges = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    st = np.where(edges == 1)[0]
    en = np.where(edges == -1)[0]
    for e, s_ in zip(en[:-1], st[1:]):  # gap [e, s_)
        if (s_ - e) <= max_gap_s * fs and a[e:s_].all():
            m[e:s_] = True
    return m


def parse_ulog(
    path: str,
    fs: float = 100.0,
    savgol_window: int = 11,
    savgol_order: int = 3,
    inflight_min_u: float = 0.2,
    flip_accel_z: str = "auto",
    antialias_hz: float = 0.0,
) -> tuple[pd.DataFrame, dict]:
    u = ULog(str(path))
    meta: dict = {"path": str(path), "fs": fs, "antialias_hz": antialias_hz, "antialiased_native_hz": {}}
    aa = dict(antialias_hz=antialias_hz, fs=fs, info=meta["antialiased_native_hz"])
    meta["ver_sw"] = u.msg_info_dict.get("ver_sw_release") or u.msg_info_dict.get("ver_sw")
    meta["params"] = {p: u.initial_parameters.get(p) for p in PARAMS_OF_INTEREST}
    meta["topics"] = sorted({d.name for d in u.data_list})
    meta["rates_hz"] = {}
    for d in u.data_list:
        ts = d.data["timestamp"]
        dur = (ts[-1] - ts[0]) / 1e6 if len(ts) > 1 else 0.0
        meta["rates_hz"][f"{d.name}[{d.multi_id}]"] = round(len(ts) / dur, 1) if dur > 0 else None

    sc = _get(u, "sensor_combined")
    if sc is None:
        raise ParseError("sensor_combined missing")
    t_sc = _ts(sc)
    t0 = t_sc[0]
    tg = np.arange(0.0, t_sc[-1] - t0, 1.0 / fs)
    N = len(tg)
    out = {"t": tg}

    # --- IMU ---
    t, cols = _dedup(
        t_sc - t0,
        [sc.data[f"accelerometer_m_s2[{i}]"] for i in range(3)] + [sc.data[f"gyro_rad[{i}]"] for i in range(3)],
    )
    for i, nm in enumerate(["fb_x", "fb_y", "fb_z"]):
        out[nm] = _resample(tg, t, cols[i], name="sensor_combined", **aa)
    for i, nm in enumerate(["w_x", "w_y", "w_z"]):
        out[nm] = _resample(tg, t, cols[3 + i], name="sensor_combined", **aa)

    # --- attitude ---
    att = _get(u, "vehicle_attitude")
    if att is None:
        raise ParseError("vehicle_attitude missing")
    t, cols = _dedup(_ts(att) - t0, [att.data[f"q[{i}]"] for i in range(4)])
    q = np.stack([_interp_lin(tg, t, c) for c in cols], 1)
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    for i, nm in enumerate(["q_w", "q_x", "q_y", "q_z"]):
        out[nm] = q[:, i]

    # --- local position (NED) ---
    lp = _get(u, "vehicle_local_position")
    if lp is None:
        raise ParseError("vehicle_local_position missing")
    t, cols = _dedup(_ts(lp) - t0, [lp.data[k] for k in ["vx", "vy", "vz", "x", "y", "z"]])
    for i, nm in enumerate(["vx", "vy", "vz", "x", "y", "z"]):
        out[nm] = _interp_lin(tg, t, cols[i])

    # --- controller demand (roll, pitch, yaw, thrust) ---
    ac = _get(u, "actuator_controls_0")
    if ac is not None:
        meta["ctrl_source"] = "actuator_controls_0"
        t, cols = _dedup(_ts(ac) - t0, [ac.data[f"control[{i}]"] for i in range(4)])
        for i in range(4):
            out[f"ctrl_{i}"] = _resample(tg, t, cols[i], zoh=True, name="actuator_controls_0", **aa)
    else:
        tq = _get(u, "vehicle_torque_setpoint")
        th = _get(u, "vehicle_thrust_setpoint")
        if tq is None or th is None:
            raise ParseError("neither actuator_controls_0 nor torque/thrust setpoints present")
        meta["ctrl_source"] = "vehicle_torque_setpoint+vehicle_thrust_setpoint"
        t, cols = _dedup(_ts(tq) - t0, [tq.data[f"xyz[{i}]"] for i in range(3)])
        for i in range(3):
            out[f"ctrl_{i}"] = _resample(tg, t, cols[i], zoh=True, name="vehicle_torque_setpoint", **aa)
        t, cols = _dedup(_ts(th) - t0, [th.data["xyz[2]"]])
        out["ctrl_3"] = -_resample(
            tg, t, cols[0], zoh=True, name="vehicle_thrust_setpoint", **aa
        )  # thrust demand in [0,1], up is -z

    # --- motor outputs ---
    am = _get(u, "actuator_motors")
    ao = _get(u, "actuator_outputs", 0)
    if ao is not None:
        t, cols = _dedup(_ts(ao) - t0, [ao.data[f"output[{i}]"] for i in range(4)])
        pwm = np.stack([_resample(tg, t, c, zoh=True, name="actuator_outputs", **aa) for c in cols], 1).astype(float)
        for i in range(4):
            out[f"pwm_{i}"] = pwm[:, i]
        pmin = meta["params"].get("PWM_MIN") or meta["params"].get("PWM_MAIN_MIN")
        pmax = meta["params"].get("PWM_MAX") or meta["params"].get("PWM_MAIN_MAX")
        if np.nanmax(pwm) > 100:  # microseconds
            lo = float(pmin) if pmin else 1000.0
            hi = float(pmax) if pmax else 2000.0
            meta["pwm_norm"] = f"({lo},{hi}) us"
            upwm = np.clip((pwm - lo) / (hi - lo), 0, 1)
        elif np.nanmin(pwm) < -0.01:  # [-1,1]
            meta["pwm_norm"] = "[-1,1]"
            upwm = np.clip((pwm + 1) / 2, 0, 1)
        else:
            meta["pwm_norm"] = "[0,1]"
            upwm = np.clip(pwm, 0, 1)
        for i in range(4):
            out[f"u_pwm_{i}"] = upwm[:, i]
        meta["pwm_source"] = "actuator_outputs[0]"
    elif am is not None:
        t, cols = _dedup(_ts(am) - t0, [am.data[f"control[{i}]"] for i in range(4)])
        for i in range(4):
            v = _resample(tg, t, cols[i], zoh=True, name="actuator_motors", **aa).astype(float)
            out[f"pwm_{i}"] = v
            out[f"u_pwm_{i}"] = np.clip(np.nan_to_num(v), 0, 1)
        meta["pwm_source"] = "actuator_motors"
        meta["pwm_norm"] = "[0,1]"
    else:
        for i in range(4):
            out[f"pwm_{i}"] = np.full(N, np.nan)
            out[f"u_pwm_{i}"] = np.full(N, np.nan)
        meta["pwm_source"] = None

    # --- post-injection PWM (RflyMAD custom topic, 10 Hz) ---
    aor = _get(u, "actuator_outputs_real", 0)
    meta["has_pwm_real"] = aor is not None and "output[0]" in aor.data
    if meta["has_pwm_real"]:
        t, cols = _dedup(_ts(aor) - t0, [aor.data[f"output[{i}]"] for i in range(4)])
        for i in range(4):
            out[f"pwm_real_{i}"] = _interp_zoh(tg, t, cols[i]).astype(float)

    # --- battery ---
    bat = _get(u, "battery_status", 0)
    if bat is not None:
        t, cols = _dedup(_ts(bat) - t0, [bat.data["voltage_v"], bat.data["current_a"]])
        out["voltage_v"] = _interp_lin(tg, t, cols[0])
        out["current_a"] = _interp_lin(tg, t, cols[1])
    else:
        out["voltage_v"] = np.full(N, np.nan)
        out["current_a"] = np.full(N, np.nan)

    # --- estimator ratios ---
    es = _get(u, "estimator_status", 0)
    for k in ["vel_test_ratio", "pos_test_ratio", "hgt_test_ratio", "mag_test_ratio"]:
        if es is not None and k in es.data:
            t, cols = _dedup(_ts(es) - t0, [es.data[k]])
            out[k] = _interp_zoh(tg, t, cols[0])
        else:
            out[k] = np.full(N, np.nan)

    # --- ESC rpm (optional) ---
    esc = _get(u, "esc_status", 0)
    meta["has_esc_rpm"] = False
    if esc is not None and "esc[0].esc_rpm" in esc.data:
        t, cols = _dedup(_ts(esc) - t0, [esc.data[f"esc[{i}].esc_rpm"] for i in range(4)])
        rpm = np.stack([_interp_lin(tg, t, c) for c in cols], 1)
        if np.nanmax(np.abs(rpm)) > 0:
            meta["has_esc_rpm"] = True
            for i in range(4):
                out[f"esc_rpm_{i}"] = rpm[:, i]

    # --- armed flag ---
    arm = _get(u, "actuator_armed")
    vs = _get(u, "vehicle_status")
    if arm is not None:
        t, cols = _dedup(_ts(arm) - t0, [arm.data["armed"]])
        armed = _interp_zoh(tg, t, cols[0]).astype(bool)
        meta["armed_source"] = "actuator_armed"
    elif vs is not None and "arming_state" in vs.data:
        t, cols = _dedup(_ts(vs) - t0, [vs.data["arming_state"]])
        armed = _interp_zoh(tg, t, cols[0]) == 2
        meta["armed_source"] = "vehicle_status.arming_state"
    else:
        armed = np.ones(N, bool)
        meta["armed_source"] = None
    out["armed"] = armed

    df = pd.DataFrame(out)

    # --- derived ---
    ctrl = df[[f"ctrl_{i}" for i in range(4)]].to_numpy()
    uu = mixer_command(ctrl)
    for i in range(4):
        df[f"u_{i}"] = uu[:, i]
    R = quat_to_R(q)
    v = df[["vx", "vy", "vz"]].to_numpy()
    vb = np.einsum("nji,nj->ni", R, v)  # R^T v
    df["vb_x"], df["vb_y"], df["vb_z"] = vb[:, 0], vb[:, 1], vb[:, 2]
    for a in ["x", "y", "z"]:
        df[f"wdot_{a}"] = savgol_filter(df[f"w_{a}"].to_numpy(), savgol_window, savgol_order, deriv=1, delta=1.0 / fs)
    df["P_elec"] = df["voltage_v"] * df["current_a"]
    df["inflight"] = inflight_mask(df["armed"].to_numpy(), uu.mean(1), df["z"].to_numpy(), fs, min_u=inflight_min_u)

    # inflight interval = longest contiguous inflight run (after filling short throttle dips)
    infl = df["inflight"].to_numpy()
    if infl.any():
        edges = np.diff(np.concatenate([[0], infl.astype(int), [0]]))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        k = int(np.argmax(ends - starts))
        meta["t_inflight"] = [float(tg[starts[k]]), float(tg[ends[k] - 1])]
        meta["n_inflight_runs"] = int(len(starts))
    else:
        meta["t_inflight"] = None
        meta["n_inflight_runs"] = 0
    meta["duration_s"] = float(tg[-1])
    meta["t0_us"] = float(t0 * 1e6)

    # accelerometer z sign convention at hover (expect about -9.81 in FRD)
    hov = (
        df["inflight"]
        & (np.linalg.norm(v, axis=1) < 0.5)
        & (np.linalg.norm(df[["w_x", "w_y", "w_z"]].to_numpy(), axis=1) < 0.2)
    )
    meta["n_hover"] = int(hov.sum())
    fbz = float(df.loc[hov, "fb_z"].median()) if hov.any() else float("nan")
    meta["hover_fb_z_raw"] = fbz
    flipped = False
    if flip_accel_z == "auto" and np.isfinite(fbz) and fbz > 0:
        df["fb_z"] = -df["fb_z"]
        flipped = True
    elif flip_accel_z == "yes":
        df["fb_z"] = -df["fb_z"]
        flipped = True
    meta["fb_z_flipped"] = flipped
    meta["hover_u_mean"] = float(uu[hov.to_numpy()].mean()) if hov.any() else float("nan")
    meta["hover_u_pwm_mean"] = (
        float(np.nanmean(df.loc[hov, [f"u_pwm_{i}" for i in range(4)]].to_numpy())) if hov.any() else float("nan")
    )

    if meta.get("has_pwm_real"):
        lo = float(meta["params"].get("PWM_MIN") or meta["params"].get("PWM_MAIN_MIN") or 1000.0)
        hi = float(meta["params"].get("PWM_MAX") or meta["params"].get("PWM_MAIN_MAX") or 2000.0)
        for i in range(4):
            v = df[f"pwm_real_{i}"].to_numpy()
            df[f"u_real_{i}"] = np.clip((v - lo) / (hi - lo), 0, 1) if np.nanmax(v) > 100 else np.clip(v, 0, 1)

    # float32 for storage, keep t float64
    for c in df.columns:
        if c not in ("t", "armed", "inflight"):
            df[c] = df[c].astype(np.float32)
    return df, meta


def check_flight(df: pd.DataFrame, meta: dict) -> dict:
    """Sanity checks of a parsed flight. Returns dict of booleans plus numbers."""
    chk = {}
    chk["hover_fb_z_ok"] = bool(np.isfinite(meta["hover_fb_z_raw"]) and abs(abs(meta["hover_fb_z_raw"]) - 9.81) < 0.5)
    chk["hover_u_ok"] = bool(np.isfinite(meta["hover_u_mean"]) and 0.35 <= meta["hover_u_mean"] <= 0.65)
    if meta["t_inflight"]:
        a, b = meta["t_inflight"]
        seg = df[(df.t >= a + 2.0) & (df.t <= b)]
        core = [
            "fb_x",
            "fb_y",
            "fb_z",
            "w_x",
            "w_y",
            "w_z",
            "q_w",
            "vx",
            "vy",
            "vz",
            "ctrl_0",
            "ctrl_3",
            "u_0",
            "wdot_x",
        ]
        chk["no_nan_core"] = bool(not seg[core].isna().any().any())
        chk["n_inflight_s"] = float(b - a)
    else:
        chk["no_nan_core"] = False
        chk["n_inflight_s"] = 0.0
    chk["has_pwm"] = meta.get("pwm_source") is not None
    chk["has_battery"] = bool(np.isfinite(df["voltage_v"]).any())
    return chk


def plot_flight(df: pd.DataFrame, meta: dict, path: str, t_inject: float | None = None, title: str = ""):
    """4-panel check figure: fb, w, u (mixer) vs u_pwm, P_elec. Line at t_inject."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    t = df.t
    for a in ["x", "y", "z"]:
        ax[0].plot(t, df[f"fb_{a}"], lw=0.6, label=f"fb_{a}")
        ax[1].plot(t, df[f"w_{a}"], lw=0.6, label=f"w_{a}")
    for i in range(4):
        ax[2].plot(t, df[f"u_{i}"], lw=0.6, label=f"u_{i} (mixer)")
        ax[2].plot(t, df[f"u_pwm_{i}"], lw=0.6, ls="--", alpha=0.6, label=f"u_pwm_{i}")
    ax[3].plot(t, df["P_elec"], lw=0.6, color="k", label="P_elec [W]")
    for a_ in ax:
        if meta.get("t_inflight"):
            a_.axvspan(*meta["t_inflight"], color="g", alpha=0.07)
        if t_inject is not None:
            a_.axvline(t_inject, color="r", ls="--", lw=1)
        a_.legend(fontsize=6, ncol=4, loc="upper right")
        a_.grid(alpha=0.3)
    ax[0].set_ylabel("specific force [m/s²]")
    ax[1].set_ylabel("rate [rad/s]")
    ax[2].set_ylabel("motor cmd")
    ax[3].set_ylabel("power [W]")
    ax[3].set_xlabel("t [s]")
    fig.suptitle(title or meta.get("path", ""), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
