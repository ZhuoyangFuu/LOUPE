"""Least-squares fit of the physics model on the healthy part of a split's training flights.

Stages (loupe/physics/fit_theta.py):
    1. thrust, drag and torque gains by least squares on the specific force and angular acceleration
    2. torque gains and damping refitted on band-passed signals (0.5-8 Hz), per flight, which removes the slow trim
       torques of the closed-loop attitude controller
    3. aerodynamic roll / pitch moment linear in body airspeed (skipped with --no-aero-moment)
Then the aerodynamic moment is tied: one airframe constant m with m_p = m and m_r = -(b_r / b_p) m, fitted on all
training flights of the split, written into every theta of the split.

70 % of the flights are used for the fit and 30 % to report the held-out error.

Output in <out>: theta_ls.json (stages 1-3 on the fit flights), theta_tied.json, and with --crossfit the same two on
the calibration flights (theta_ls_cal.json, theta_tied_cal.json).

Example:
    python scripts/fit_physics.py --split R0_f0 --crossfit --out runs/R0_f0/physics
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loupe.data import dataset_of_split, index, load_flight, load_split
from loupe.physics.fit_theta import (
    arrays_from_table,
    fit_aero_moment,
    fit_aero_moment_tied,
    fit_theta,
    fit_torque_bandpassed,
    preprocess,
    tie_aero,
)
from loupe.physics.phys_model import predict

AXES = ["fb_x", "fb_y", "fb_z", "wdot_x", "wdot_y", "wdot_z"]
MAX_SAMPLES = 400_000
MAX_TIE_FLIGHTS = 600


def healthy_mask(d, margin=2.0, skip_takeoff=2.0):
    m = d.inflight.to_numpy() & (d.label.to_numpy() == 0)
    if np.isfinite(d.t_rel.to_numpy()).any():
        m &= d.t_rel.to_numpy() < -margin
    if m.any():
        t0 = d.t[m].iloc[0]
        m &= d.t.to_numpy() > t0 + skip_takeoff
    return m


def fit_ls(fids, pre, a2_zero, aero_moment, band, rng):
    """Stages 1-3 on a list of flights. Returns (theta, report)."""
    t0 = time.time()
    rng.shuffle(fids)
    n_fit = int(round(0.7 * len(fids)))
    fit_ids, ho_ids = fids[:n_fit], fids[n_fit:]
    healthy, full = {}, {}
    for fid in fids:
        d = load_flight(fid)
        m = healthy_mask(d)
        arr = arrays_from_table(d, m, pre)
        if len(arr[3]) > 200:
            healthy[fid] = arr
            full[fid] = (*arrays_from_table(d, None, pre), m)

    def stack(ids, cap):
        parts = [healthy[f] for f in ids if f in healthy]
        arr = [np.concatenate([p[i] for p in parts]) for i in range(4)]
        if len(arr[3]) > cap:
            sel = rng.choice(len(arr[3]), cap, replace=False)
            arr = [x[sel] for x in arr]
        return arr

    vb, w, u, y = stack(fit_ids, MAX_SAMPLES)
    th, info = fit_theta(vb, w, u, y, fix_gyro=True, loss="linear", a2_zero=a2_zero)
    th.fc_hz = pre["fc_hz"]
    th.u_fc_hz = pre["u_fc_hz"]
    th.u_tau_s = pre.get("u_tau_s", 0.0)
    th.yaw_jr = 0.0
    fit_full = [full[f] for f in fit_ids if f in healthy]
    th, torque_info = fit_torque_bandpassed(fit_full, th, fs=100.0, band=band)
    report = {"torque_fit": torque_info}
    if aero_moment:
        th, report["aero_fit"] = fit_aero_moment(fit_full, th)
    rms = lambda a: dict(zip(AXES, np.sqrt(((predict(*a[:3], th) - a[3]) ** 2).mean(0)).round(4).tolist()))
    ho = stack(ho_ids, MAX_SAMPLES)
    report.update(
        n_flights=len(fids),
        n_fit_flights=len(fit_full),
        n_fit_samples=int(len(y)),
        rms_fit=rms((vb, w, u, y)),
        rms_heldout=rms(ho),
        y_std_heldout=dict(zip(AXES, ho[3].std(0).round(4).tolist())),
        preproc=pre,
        elapsed_s=time.time() - t0,
    )
    return th, report


def tie(flights_by_theta):
    """Tied aerodynamic moment from (flight ids, theta) pairs; each flight is preprocessed with its own theta."""
    F, T = [], []
    for fids, th in flights_by_theta:
        if len(fids) > MAX_TIE_FLIGHTS:
            fids = list(np.random.default_rng(0).choice(fids, MAX_TIE_FLIGHTS, replace=False))
        for f in fids:
            d = load_flight(f)
            F.append((*arrays_from_table(preprocess(d, **th.pre) if th.pre else d), healthy_mask(d)))
            T.append(th)
    return fit_aero_moment_tied(F, T)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True)
    ap.add_argument("--crossfit", action="store_true", help="also fit on the calibration flights")
    ap.add_argument("--a2-zero", action="store_true", help="thrust linear in the input (rotor-speed input)")
    ap.add_argument("--tau", type=float, default=0.03, help="motor time constant [s] (0 for measured rotor speed)")
    ap.add_argument("--no-aero-moment", action="store_true", help="skip stage 3 (no airspeed logged)")
    ap.add_argument("--fc", type=float, default=10.0, help="low-pass of the IMU signals and the motor input [Hz]")
    ap.add_argument("--band", nargs=2, type=float, default=[0.5, 8.0], help="torque refit band [Hz]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sp = load_split(a.split)
    idx = index(dataset_of_split(a.split))
    pre = {"fc_hz": a.fc, "u_fc_hz": a.fc}
    if a.tau:
        pre["u_tau_s"] = a.tau
    roles = ["fit", "cal"] if a.crossfit else ["fit"]
    thetas = {}
    for role in roles:
        keep = set(sp[role])
        fids = [f for f in idx.index[idx.ok == True] if f in keep]  # index order, as the stored results
        th, report = fit_ls(fids, pre, a.a2_zero, not a.no_aero_moment, tuple(a.band), np.random.default_rng(a.seed))
        thetas[role] = th
        suffix = "" if role == "fit" else "_cal"
        th.save(os.path.join(a.out, f"theta_ls{suffix}.json"), report)
        print(f"{role}: {report['n_fit_flights']} flights, held-out rms {report['rms_heldout']}")

    m, info = tie([(list(sp[r]), thetas[r]) for r in roles])
    print(f"tied aerodynamic moment m = {m:.4f}")
    for role in roles:
        suffix = "" if role == "fit" else "_cal"
        tie_aero(thetas[role], m).save(
            os.path.join(a.out, f"theta_tied{suffix}.json"), extra={"aero_tie": {**info, "m": m}}
        )
    json.dump({**info, "m": m}, open(os.path.join(a.out, "tie_info.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
