"""Per-window inputs of the evidence head for one flight role of a calibrated detector.

Roles:
    val, test   the windows written by detect.py (detect_val / detect), plus state and raw summaries
    calpool     the detector's calibration pool at the evaluation stride (healthy parts of the calibration flights,
                and of the fit flights scored by the calibration-flight model when the detector is cross-fitted)
    trainpool   every window of the fit and calibration flights, labels included, each scored by the model that
                did not see the flight; the head is trained on these

Output: <out>.parquet, one row per window.

Example:
    python scripts/head_features.py --detector runs/R0_f0/detectors/loupe --role trainpool \
        --out runs/R0_f0/features/loupe_trainpool
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loupe.data import info, load_flight
from loupe.detect.pipeline import Detector, healthy_part, resolve
from loupe.eval.metrics import label_windows
from loupe.head.features import window_extras
from loupe.learn.residual_net import load_gphi

CROSSFIT_KEY = -1
KEEP = [
    "flight_id",
    "kind",
    "y",
    "crossfit",
    "t_start",
    "t_end",
    "p_res",
    "p_anom",
    "p_nuis",
    "lam_0",
    "lam_1",
    "lam_2",
    "lam_3",
    "s",
    "w_x",
    "w_y",
    "c_x",
    "c_y",
    "sat_frac",
    "alarm",
    "z",
    "verdict",
    "sat_flag",
]


def stored_windows(detector_dir, role):
    WA = pd.read_parquet(os.path.join(detector_dir, "detect" if role == "test" else "detect_val", "windows.parquet"))
    parts = []
    for fid, W in WA.groupby("flight_id", sort=False):
        parts.append(window_extras(W[[c for c in KEEP if c in W]], load_flight(fid)))
    return parts


def pool_windows(detector_dir, role):
    det = Detector.load(detector_dir)
    sp = json.load(open(os.path.join(detector_dir, "splits.json")))
    rows = [(f, False) for f in sp["cal"]]
    crossfit = isinstance(det.th, dict) and CROSSFIT_KEY in det.th
    if crossfit:
        rows += [(f, True) for f in sp["fit"]]
        cf = det.info.get("crossfit_gphi")
        g_fit, g_cal = det.g, (load_gphi(resolve(cf, detector_dir)).as_callable() if cf else None)
        if g_fit is not None:
            det.g = lambda d: (g_cal if int(d.airframe_mm.iloc[0]) == CROSSFIT_KEY else g_fit)(d)
    airframe = next(k for k in det.th if k != CROSSFIT_KEY) if isinstance(det.th, dict) else 0

    parts = []
    for fid, xf in rows:
        df = load_flight(fid)
        df["airframe_mm"] = CROSSFIT_KEY if xf else airframe
        d = healthy_part(df) if role == "calpool" else df
        if len(d) <= 300:
            continue
        W = det.pvalues(det.windows(d))
        if len(W) == 0:
            continue
        W["flight_id"] = fid
        W["alarm"] = False
        W["sat_flag"] = False
        W["verdict"] = ""
        if role == "calpool":
            W["kind"] = "cal"
            W["y"] = 0
        else:
            r = info(fid)
            ft = r.fault_type
            W["kind"] = "healthy" if ft == "no_fault" else ("anom" if ft == "motor" else "other")
            healthy = ft == "no_fault"
            W["y"] = label_windows(W, np.nan if healthy else r.rc_t_inject, np.nan if healthy else r.rc_t_end_inject)
            W["crossfit"] = xf
        parts.append(window_extras(W[[c for c in KEEP if c in W]], df, df_state=d))
    return parts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--detector", required=True)
    ap.add_argument("--role", required=True, choices=["val", "test", "calpool", "trainpool"])
    ap.add_argument("--out", required=True, help="output path without the .parquet suffix")
    a = ap.parse_args()
    if os.path.exists(a.out + ".parquet"):
        print("exists", a.out)
        return
    parts = stored_windows(a.detector, a.role) if a.role in ("val", "test") else pool_windows(a.detector, a.role)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.concat(parts, ignore_index=True).to_parquet(a.out + ".parquet")
    print(f"{sum(len(p) for p in parts)} windows of {len(parts)} flights -> {a.out}.parquet")


if __name__ == "__main__":
    main()
