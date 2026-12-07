"""Run a calibrated detector on the validation or test flights of its split.

Output in <detector>/detect (test) or <detector>/detect_val (validation):
    windows.parquet   one row per 1 s window (0.5 s stride): channel scores, p-values, CUSUM, alarm, verdict, label y
    per_flight.csv    alarms before and after the fault onset, detection delay, isolation
    summary.json      false alarms per hour, detection rates, AUROC

Example:
    python scripts/detect.py --detector runs/R0_f0/detectors/loupe --which test
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loupe.data import info, load_flight
from loupe.detect.pipeline import Detector
from loupe.eval.metrics import label_windows, per_flight_record, summarize


def flights_of(sp, which):
    return (
        [(f, "healthy") for f in sp.get(f"{which}_healthy", [])]
        + [(f, "anom") for f in sp.get(f"{which}_anom", [])]
        + [(f, "other") for f in sp.get(f"{which}_other", [])]
    )


def fault_times(r, kind):
    if kind == "healthy":
        return np.nan, np.nan
    tin = r.rc_t_inject if np.isfinite(r.rc_t_inject) else np.nan
    tend = r.rc_t_end_inject if np.isfinite(r.rc_t_end_inject) else np.nan
    return tin, tend


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--detector", required=True, help="directory written by calibrate.py")
    ap.add_argument("--which", default="test", choices=["test", "val"])
    a = ap.parse_args()
    t0 = time.time()

    det = Detector.load(a.detector)
    sp = json.load(open(os.path.join(a.detector, "splits.json")))
    flights = flights_of(sp, a.which)
    if not flights:
        print(f"no {a.which} flights in this split")
        return
    out = os.path.join(a.detector, "detect" if a.which == "test" else f"detect_{a.which}")
    os.makedirs(out, exist_ok=True)

    lam_tau = float(det.info.get("cal_dlam_p99", 0.05))
    event_class = sp.get("event_class", {})
    step_s = det.eval_stride / 100.0
    per_flight, windows = [], []
    for i, (fid, kind) in enumerate(flights):
        W = det.detect(load_flight(fid))
        if len(W) == 0:
            continue
        r = info(fid)
        W["flight_id"] = fid
        W["kind"] = kind
        W["y"] = label_windows(W, *fault_times(r, kind))
        windows.append(W)
        per_flight.append(per_flight_record(W, r, kind, fid, step_s, lam_tau=lam_tau, event_class=event_class.get(fid)))
        if i % 20 == 0:
            print(f"{i}/{len(flights)} flights, {time.time() - t0:.0f} s", flush=True)

    PF = pd.DataFrame(per_flight)
    WA = pd.concat(windows, ignore_index=True)
    PF.to_csv(os.path.join(out, "per_flight.csv"), index=False)
    WA.to_parquet(os.path.join(out, "windows.parquet"))
    hold = int(round(det.cus["holdoff_s"] / step_s))
    S = summarize(WA, PF, step_s, det.cus["drift"], hold, det.h)
    S.update(which=a.which, channels=det.channels, mu=det.mu, lam_tau=lam_tau, elapsed_s=time.time() - t0)
    json.dump(S, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print(
        f"false alarms {S['far_all_neg_per_h']:.2f} / h, detected within 30 s "
        f"{S['delay_alarm_all']['detected_30s_frac']:.3f} -> {out}"
    )


if __name__ == "__main__":
    main()
