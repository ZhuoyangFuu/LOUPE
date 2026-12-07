"""Calibrate a window detector on the training flights of a split.

The detector uses a physics model (theta) and optionally a learned residual correction (g_phi). Calibration fits the
residual scale on the fit flights, then selects the sparsity weight, the conformal calibration scores and the CUSUM
threshold on the calibration flights. With --crossfit-theta / --crossfit-gphi (models trained on the calibration
flights only) the fit flights join the calibration pool, scored by the model that did not see them.

Output: <out>/detector.json and <out>/splits.json (the split with the flight lists actually used).

Example (real flights, LOUPE):
    python scripts/calibrate.py --split R0_f0 --theta runs/R0_f0/pinn/theta_ens.json --gphi runs/R0_f0/pinn/gphi_ens.pt \
        --crossfit-theta runs/R0_f0/pinn/theta_ens_cal.json --crossfit-gphi runs/R0_f0/pinn/gphi_ens_cal.pt \
        --channels res anom --res-weight 0.5 --yaw-trim 0.99 --out runs/R0_f0/detectors/loupe
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loupe.data import load_flight, load_split
from loupe.detect.channels import residual_samples
from loupe.detect.pipeline import Detector, healthy_part, load_configs
from loupe.learn.residual_net import load_gphi
from loupe.physics.nuisance_map import nu_names
from loupe.physics.phys_model import Theta

CROSSFIT_KEY = -1  # pseudo airframe key of the fit flights in a cross-fitted calibration pool
MIN_SAMPLES = 300  # flights with fewer healthy in-flight samples (3 s) are skipped


def is_simulated(fid):
    return fid.startswith(("SIL_", "HIL_"))


def healthy_flights(ids, airframe=None):
    out = []
    for f in ids:
        d = healthy_part(load_flight(f))
        if len(d) > MIN_SAMPLES:
            out.append(d if airframe is None else d.assign(airframe_mm=airframe))
    return out


def yaw_trim_box(det, fit_dfs, q):
    """Bound of the yaw-trim nuisance: quantile q of |1 s mean yaw residual| on the healthy fit flights."""
    ry = [residual_samples(det.tx(d), det.th_for(d), det.g)[:, 5] for d in fit_dfs]
    ry = np.concatenate([r[: len(r) // 100 * 100].reshape(-1, 100).mean(1) for r in ry])
    return float(np.quantile(np.abs(ry), q)), len(ry)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True)
    ap.add_argument("--theta", required=True, help="physics parameters (json)")
    ap.add_argument("--gphi", default=None, help="residual network; omit for the physics-only detector")
    ap.add_argument("--crossfit-theta", default=None, help="theta trained on the calibration flights only")
    ap.add_argument("--crossfit-gphi", default=None, help="g_phi trained on the calibration flights only")
    ap.add_argument("--channels", nargs="+", default=["res", "anom"])
    ap.add_argument("--alarm-channels", nargs="+", default=None, help="channels that drive the CUSUM (default: all)")
    ap.add_argument(
        "--res-weight",
        type=float,
        default=None,
        help="weight of the residual channel in the CUSUM score (default: Fisher combination)",
    )
    ap.add_argument(
        "--aero",
        nargs=2,
        type=float,
        default=None,
        metavar=("K_MAX", "WIND_MAX"),
        help="add the aerodynamic nuisance (drag scale, wind speed in m/s) with these bounds",
    )
    ap.add_argument("--yaw-trim", type=float, default=None, metavar="Q", help="add a bounded yaw-trim nuisance")
    ap.add_argument("--sigma-mode", default="highpass", choices=["raw", "highpass"])
    ap.add_argument(
        "--u-source",
        default="sat",
        choices=["mixer", "sat"],
        help="motor input: mixer output, or logged PWM where the mixer saturates",
    )
    ap.add_argument("--w-frame", default="world", choices=["body", "world"], help="frame of the external force")
    ap.add_argument("--wz-max", type=float, default=0.0, help="bound of the vertical external force")
    ap.add_argument(
        "--arm-length",
        type=float,
        default=None,
        help="rotor distance from the centre [m] (default 0.17 simulated, 0.225 real)",
    )
    ap.add_argument("--max-fit-flights", type=int, default=300)
    ap.add_argument("--max-cal-flights", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)

    sp = load_split(a.split)
    sp.pop("summary", None)
    rng = np.random.default_rng(a.seed)
    if len(sp["fit"]) > a.max_fit_flights:
        sp["fit"] = [str(f) for f in rng.choice(sp["fit"], a.max_fit_flights, replace=False)]
    json.dump(sp, open(os.path.join(a.out, "splits.json"), "w"), indent=1)

    cfg_m, cfg_d = load_configs()
    js = cfg_m["joint_solve"]
    cfg_d["channels"] = a.channels
    cfg_d["alarm_channels"] = a.alarm_channels
    cfg_d["res_weight"] = a.res_weight
    if a.aero:
        js.update(aero=True, k_max=a.aero[0], wind_max=a.aero[1])
    js["w_frame"] = a.w_frame
    js["wz_max"] = a.wz_max
    arm = a.arm_length or (0.17 if is_simulated(sp["fit"][0]) else 0.225)

    g = load_gphi(a.gphi).as_callable() if a.gphi else None
    det = Detector(Theta.load(a.theta), g, cfg_m, cfg_d, arm_length=arm, u_source=a.u_source)

    fit_dfs = healthy_flights(sp["fit"])
    det.fit_sigma(fit_dfs, mode=a.sigma_mode)
    print("sigma", np.round(det.sigma, 4))
    if a.yaw_trim:
        js["yaw_max"], n = yaw_trim_box(det, fit_dfs, a.yaw_trim)
        det.yaw_trim = True
        det.nu_names = nu_names(det.aero, True)
        print(f"yaw-trim bound {js['yaw_max']:.3f} rad/s^2 from {n} healthy 1 s means")
    if "power" in det.channels:
        det.fit_power_model(fit_dfs)

    cal_dfs = healthy_flights(sp["cal"])[: a.max_cal_flights]
    if a.crossfit_theta:
        # fit flights join the calibration pool under the key CROSSFIT_KEY, scored by the calibration-flight model;
        # every other flight (test flights included) keeps the fit-flight model
        mm0 = int(cal_dfs[0].airframe_mm.iloc[0])
        det.th = {mm0: det.th, CROSSFIT_KEY: Theta.load(a.crossfit_theta)}
        det.arm = {mm0: arm, CROSSFIT_KEY: arm}
        if a.crossfit_gphi:
            g_fit, g_cal = det.g, load_gphi(a.crossfit_gphi).as_callable()
            det.g = lambda d: (g_cal if int(d.airframe_mm.iloc[0]) == CROSSFIT_KEY else g_fit)(d)
        cal_dfs += healthy_flights(sp["fit"], airframe=CROSSFIT_KEY)

    det.select_mu(cal_dfs)
    print("mu", det.mu)
    det.calibrate_conformal(cal_dfs)
    print("calibration windows", det.info["n_cal_windows"])
    det.calibrate_cusum(cal_dfs)
    print(f"CUSUM h {det.h:.2f} over {det.info['cusum_cal_hours']:.2f} h of calibration flight")

    rel = lambda p: os.path.relpath(os.path.abspath(p), os.path.abspath(a.out)) if p else None
    bounds = {
        k: v
        for k, v in det._solve_kw().items()
        if k in ("s_bounds", "w_max", "c_max", "k_max", "wind_max", "yaw_max", "wz_max")
    }
    if det.aero:
        bounds["aero"] = True
    bounds["w_frame"] = det.w_frame
    det.info.update(
        split=a.split,
        theta=rel(a.theta),
        gphi=rel(a.gphi),
        crossfit_theta=rel(a.crossfit_theta),
        crossfit_gphi=rel(a.crossfit_gphi),
        n_fit_dfs=len(fit_dfs),
        n_cal_dfs=len(cal_dfs),
        joint_solve_bounds=bounds,
        elapsed_s=time.time() - t0,
    )
    det.save(os.path.join(a.out, "detector.json"))
    print("->", a.out)


if __name__ == "__main__":
    main()
