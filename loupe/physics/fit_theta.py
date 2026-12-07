"""Least-squares identification of the physical parameters theta.

Data: healthy in-flight samples. Stage 1 fits all parameters with ``scipy.optimize.least_squares`` (rows standardized
by their sample std, bounds a1, a2, d >= 0). Stage 2 refits the torque gains and rate damping on band-passed signals
(``fit_torque_bandpassed``), stage 3 the quasi-steady aerodynamic moment (``fit_aero_moment``). Optional bootstrap
standard errors over flight resamples.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .phys_model import Theta, THETA_NAMES, predict_from_array


def _residuals(theta_arr, vb, w, u, y, row_std, c_v):
    return ((predict_from_array(theta_arr, vb, w, u, c_v) - y) / row_std).ravel()


def fit_theta(
    vb,
    w,
    u,
    y,
    init: Theta | None = None,
    c_v: float = 0.0,
    max_nfev: int = 200,
    yaw_sign_free: bool = True,
    fix_gyro: bool = False,
    loss: str = "linear",
    a2_zero: bool = False,
) -> tuple[Theta, dict]:
    """vb, w (N,3), u (N,4), y (N,6) = [fb; wdot]. Returns (Theta, info)."""
    init = init or Theta()
    x0 = init.to_array()
    row_std = y.std(0) + 1e-9
    lo = np.full(len(THETA_NAMES), -np.inf)
    hi = np.full(len(THETA_NAMES), np.inf)
    lo[[0, 1, 2, 3, 4]] = 0.0  # a1, a2, d >= 0
    lo[[5, 6]] = 0.0  # b_r, b_p > 0 (geometry)
    if not yaw_sign_free:
        lo[7] = 0.0
    lo[[8, 9, 10]] = -1.0
    hi[[8, 9, 10]] = 1.0  # |(Iyy-Izz)/Ixx| <= 1 for any rigid body
    if fix_gyro:
        lo[[8, 9, 10]] = -1e-9
        hi[[8, 9, 10]] = 1e-9
        x0[[8, 9, 10]] = 0.0
    if a2_zero:  # linear thrust T = a1 u, the model class of the PINN layer
        lo[1] = 0.0
        hi[1] = 1e-12
        x0[1] = 0.0
    lo[[11, 12, 13]] = 0.0  # rate damping is dissipative
    x0 = np.clip(x0, lo + 1e-6, hi)
    # A Huber loss shrinks the torque gains about 3x on real closed-loop data, so the default loss is linear.
    res = least_squares(
        _residuals,
        x0,
        args=(vb, w, u, y, row_std, c_v),
        loss=loss,
        f_scale=1.0,
        bounds=(lo, hi),
        max_nfev=max_nfev,
        x_scale="jac",
    )
    th = Theta.from_array(res.x, c_v)
    yhat = predict_from_array(res.x, vb, w, u, c_v)
    rms = np.sqrt(((yhat - y) ** 2).mean(0))
    info = {
        "rms": dict(zip(["fb_x", "fb_y", "fb_z", "wdot_x", "wdot_y", "wdot_z"], rms.tolist())),
        "n": int(len(y)),
        "cost": float(res.cost),
        "status": int(res.status),
    }
    return th, info


def bootstrap_theta(flight_arrays: list[tuple], n_boot: int = 200, seed: int = 0, **kw):
    """flight_arrays: list of (vb, w, u, y) per flight. Returns (mean, std) over bootstrap resamples."""
    rng = np.random.default_rng(seed)
    F = len(flight_arrays)
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, F, F)
        parts = [flight_arrays[i] for i in idx]
        vb = np.concatenate([p[0] for p in parts])
        w = np.concatenate([p[1] for p in parts])
        u = np.concatenate([p[2] for p in parts])
        y = np.concatenate([p[3] for p in parts])
        th, _ = fit_theta(vb, w, u, y, **kw)
        samples.append(th.to_array())
    S = np.array(samples)
    return dict(zip(THETA_NAMES, S.mean(0).tolist())), dict(zip(THETA_NAMES, S.std(0).tolist()))


def preprocess(
    df,
    fc_hz: float | None = None,
    u_tau_s: float | None = None,
    fs: float = 100.0,
    u_fc_hz: float | None = None,
    yaw_jr: float | None = None,
):
    """Signal conditioning applied identically in fitting and detection (stored with theta as ``preproc``).

    fc_hz:   zero-phase 2nd-order Butterworth low-pass on fb and w (vibration rejection); wdot is then the
             central difference of the filtered w instead of the Savitzky-Golay derivative. None = raw.
    u_tau_s: causal first-order motor/ESC lag on the command u (response lags the command by 20-70 ms on
             real vehicles, and the SIL command topic is a 20 Hz staircase). None = raw.
    yaw_jr:  rotor-inertia reaction torque on the yaw axis: a rotor that spins up pushes the frame the same way as
             its drag torque, so wdot_z = b_y Y.T + j_r Y.dT/dt; the known term j_r * Y.d(u_lag)/dt [rad/s^2] is
             subtracted from the measured yaw acceleration. None = off.
    Returns a copy with fb_*, w_*, wdot_*, u_* replaced.
    """
    from scipy.signal import butter, filtfilt

    d = df.copy()
    if u_fc_hz and not fc_hz:
        raise ValueError("u_fc_hz needs fc_hz")
    if fc_hz:
        b, a = butter(2, fc_hz / (fs / 2))
        for c in ["fb_x", "fb_y", "fb_z", "w_x", "w_y", "w_z"]:
            d[c] = filtfilt(b, a, d[c].to_numpy(float))
        for ax in ["x", "y", "z"]:
            d[f"wdot_{ax}"] = np.gradient(d[f"w_{ax}"].to_numpy(float), 1.0 / fs)
    if u_fc_hz:
        # the model is linear in T(u) (a2 = 0 on every fit), so filtering u = filtering y_hat with the IMU filter
        b, a = butter(2, u_fc_hz / (fs / 2))
        for i in range(4):
            d[f"u_{i}"] = filtfilt(b, a, d[f"u_{i}"].to_numpy(float))
    if u_tau_s:
        al = np.exp(-1.0 / (fs * u_tau_s))
        for i in range(4):
            x = d[f"u_{i}"].to_numpy(float)
            yf = np.empty_like(x)
            acc = x[0]
            for k in range(len(x)):
                acc = al * acc + (1 - al) * x[k]
                yf[k] = acc
            d[f"u_{i}"] = yf
    if yaw_jr:
        from .allocation import SIGN_QUAD_X

        ud = np.gradient(d[[f"u_{i}" for i in range(4)]].to_numpy(float), 1.0 / fs, axis=0)
        d["wdot_z"] = d["wdot_z"].to_numpy(float) - yaw_jr * (ud @ SIGN_QUAD_X[2])
    return d


def arrays_from_table(df, mask=None, pre: dict | None = None):
    """Pull (vb, w, u, y) float64 arrays from a parsed flight table; ``pre`` = preprocess kwargs."""
    if pre:
        df = preprocess(df, **pre)
    d = df if mask is None else df[mask]
    vb = d[["vb_x", "vb_y", "vb_z"]].to_numpy(float)
    w = d[["w_x", "w_y", "w_z"]].to_numpy(float)
    u = d[[f"u_{i}" for i in range(4)]].to_numpy(float)
    y = d[["fb_x", "fb_y", "fb_z", "wdot_x", "wdot_y", "wdot_z"]].to_numpy(float)
    return vb, w, u, y


# ---------------------------------------------------------------------------------------------------
# Closed-loop torque identification. The steady part of the command differential is the rate controller
# cancelling steady moments (aerodynamic moments at airspeed, wind, CoM trim) and carries no information about
# the torque gain: including it drives the least-squares gain towards zero (on SIL, b_p 0.16 instead of about 7).
# Fitting b (and the rate damping r) on band-passed signals per flight recovers gains that agree across hover,
# waypoint and circling flights and with the simulator truth.
# ---------------------------------------------------------------------------------------------------
def bandpass(x: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    from scipy.signal import butter, filtfilt

    b, a = butter(2, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, np.asarray(x, float), axis=0)


def fit_torque_bandpassed(flights: list[tuple], th: Theta, fs: float = 100.0, band=(0.5, 8.0), min_samples: int = 500):
    """flights: list of (vb, w, u, y, mask) FULL-length (contiguous) preprocessed arrays per flight with a boolean
    healthy mask. Per torque axis k: LS of bandpassed wdot_k on [D_k(T(u)), -w_k] -> (b_k, r_k), r_k >= 0.
    Returns (theta_copy_with_new_b_r, info) where info has per-axis R^2 and the per-flight gain spread."""
    from dataclasses import replace
    from .phys_model import thrust
    from .allocation import SIGN_QUAD_X

    H = np.zeros((3, 2, 2))
    g = np.zeros((3, 2))
    yy = np.zeros(3)
    n = 0
    per_flight = []
    for vb, w, u, y, m in flights:
        if m.sum() < min_samples or len(y) < 3 * int(fs):
            continue
        T = thrust(u, th, vb[:, 2])
        D = T @ SIGN_QUAD_X.T  # (N,3) commanded differential [m/s^2]
        Db = bandpass(D, fs, *band)[m]
        wb = -bandpass(w, fs, *band)[m]
        yb = bandpass(y[:, 3:], fs, *band)[m]
        pf = []
        for k in range(3):
            A = np.stack([Db[:, k], wb[:, k]], 1)
            H[k] += A.T @ A
            g[k] += A.T @ yb[:, k]
            yy[k] += yb[:, k] @ yb[:, k]
            pf.append(float((Db[:, k] @ yb[:, k]) / max(Db[:, k] @ Db[:, k], 1e-12)))
        per_flight.append(pf)
        n += int(m.sum())
    if n == 0:
        raise ValueError("no flights with enough samples for the torque fit")
    b = np.zeros(3)
    r = np.zeros(3)
    r2 = np.zeros(3)
    for k in range(3):
        x = np.linalg.solve(H[k] + 1e-12 * np.eye(2), g[k])
        if x[1] < 0:  # damping must be dissipative: refit without it
            x = np.array([g[k][0] / H[k][0, 0], 0.0])
        b[k], r[k] = x
        sse = yy[k] - 2 * x @ g[k] + x @ H[k] @ x
        r2[k] = 1.0 - sse / max(yy[k], 1e-12)
    pf = np.array(per_flight)
    th2 = replace(
        th, b_r=float(b[0]), b_p=float(b[1]), b_y=float(b[2]), r_x=float(r[0]), r_y=float(r[1]), r_z=float(r[2])
    )
    info = {
        "band_hz": list(band),
        "n_samples": n,
        "n_flights": len(per_flight),
        "r2_bandpassed": dict(zip(["roll", "pitch", "yaw"], r2.round(3).tolist())),
        "per_flight_gain_median": dict(zip(["b_r", "b_p", "b_y"], np.median(pf, 0).round(3).tolist())),
        "per_flight_gain_iqr": dict(
            zip(["b_r", "b_p", "b_y"], (np.percentile(pf, 75, 0) - np.percentile(pf, 25, 0)).round(3).tolist())
        ),
        "stage1_b": [th.b_r, th.b_p, th.b_y],
        "stage1_r": [th.r_x, th.r_y, th.r_z],
    }
    return th2, info


def fit_aero_moment(flights: list[tuple], th: Theta, min_samples: int = 500):
    """Stage 3: quasi-steady aerodynamic roll/pitch moment linear in body airspeed.
    flights: list of (vb, w, u, y, mask) preprocessed arrays per flight. In closed loop the steady torque residual is the
    moment the rate loop trims out, so per flight (intercept = CoM trim, removed by demeaning) LS of the roll residual on
    vb_y and of the pitch residual on vb_x. Returns (theta_copy with m_r, m_p, info)."""
    from dataclasses import replace
    from .phys_model import predict

    th0 = replace(th, m_r=0.0, m_p=0.0)
    num = np.zeros(2)
    den = np.zeros(2)
    ss_tot = np.zeros(2)
    xy = []
    for vb, w, u, y, m in flights:
        if m.sum() < min_samples:
            continue
        r = (y - predict(vb, w, u, th0))[m]
        v = vb[m]
        for k, (row, col) in enumerate([(3, 1), (4, 0)]):
            rr = r[:, row] - r[:, row].mean()
            vv = v[:, col] - v[:, col].mean()
            num[k] += vv @ rr
            den[k] += vv @ vv
            ss_tot[k] += rr @ rr
            xy.append((k, vv, rr))
    if not den.all():
        raise ValueError("no airspeed variation in the fit flights")
    m_r, m_p = num / den
    sse = np.zeros(2)
    for k, vv, rr in xy:
        sse[k] += ((rr - (m_r, m_p)[k] * vv) ** 2).sum()
    info = {
        "m_r": float(m_r),
        "m_p": float(m_p),
        "r2_within_flight": {"roll": float(1 - sse[0] / ss_tot[0]), "pitch": float(1 - sse[1] / ss_tot[1])},
    }
    return replace(th, m_r=float(m_r), m_p=float(m_p)), info


def fit_aero_moment_tied(flights: list[tuple], ths: list, min_samples: int = 500, n_boot: int = 500, seed: int = 0):
    """One aero-moment constant shared by the roll and pitch axes.

    A symmetric quad-X airframe has the same quasi-steady moment per unit airspeed about both horizontal axes, with the
    sign set by the geometry: M_y = +M vb_x, M_x = -M vb_y, so in angular acceleration m_p = m and
    m_r = -(b_r / b_p) m (b_r / b_p = J_y / J_x). Least squares on flight-demeaned residuals, as fit_aero_moment, with
    m >= 0 (nose-up moment in forward flight). Each flight uses its own theta (cross-fitted pair).
    Returns (m, info with a flight-bootstrap 95 % interval and the untied slopes).
    """
    from dataclasses import replace
    from .phys_model import predict

    P = []
    for (vb, w, u, y, m), th in zip(flights, ths):
        if m.sum() < min_samples:
            continue
        r = (y - predict(vb, w, u, replace(th, m_r=0.0, m_p=0.0)))[m]
        v = vb[m]
        k = th.b_r / th.b_p
        xp = v[:, 0] - v[:, 0].mean()
        xr = -k * (v[:, 1] - v[:, 1].mean())
        yp = r[:, 4] - r[:, 4].mean()
        yr = r[:, 3] - r[:, 3].mean()
        P.append((xp @ yp, xp @ xp, xr @ yr, xr @ xr))
    A = np.array(P)
    slope = lambda a: float((a[:, 0].sum() + a[:, 2].sum()) / max(a[:, 1].sum() + a[:, 3].sum(), 1e-12))
    rng = np.random.default_rng(seed)
    b = [slope(A[rng.integers(0, len(A), len(A))]) for _ in range(n_boot)]
    raw = slope(A)
    info = {
        "m_unconstrained": raw,
        "m_ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])],
        "pitch_only": float(A[:, 0].sum() / max(A[:, 1].sum(), 1e-12)),
        "roll_only": float(A[:, 2].sum() / max(A[:, 3].sum(), 1e-12)),
        "n_flights": int(len(A)),
    }
    return max(raw, 0.0), info


def tie_aero(th, m: float):
    """theta with the tied aero moment of fit_aero_moment_tied."""
    from dataclasses import replace

    return replace(th, m_p=float(m), m_r=float(-m * th.b_r / th.b_p))
