"""Unsupervised baselines of the paper on one split (see loupe/baselines). Each is fitted on the healthy parts of the
split's fit flights, calibrated on its calibration flights and run on its test flights, with the same window labels
and per-flight records as the detector.

Output: <out>/<method>/{detector.json, detect/{per_flight.csv, windows.parquet, summary.json}}

Example:
    python scripts/baselines.py --split R0_f0 --theta runs/R0_f0/physics/theta_ls.json --out runs/R0_f0/baselines
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loupe.baselines import classic
from loupe.baselines.deep import deep_baseline
from loupe.data import info, load_flight, load_split
from loupe.detect.pipeline import healthy_part
from loupe.eval.metrics import label_windows, per_flight_record, summarize
from loupe.physics.phys_model import Theta

METHODS = ["sigma3", "lstm_ae", "iforest", "ekf", "autocorr", "tranad", "usad"]


def build(name, fit_dfs, theta_path, device):
    if name == "sigma3":
        tj = json.load(open(theta_path))
        th = Theta(**{k: v for k, v in tj.items() if k in Theta.__dataclass_fields__ and k not in ("m_r", "m_p")})
        return classic.sigma3(fit_dfs, th)
    if name == "lstm_ae":
        return classic.lstm_ae(fit_dfs, device)
    if name == "iforest":
        return classic.iforest(fit_dfs)
    if name == "ekf":
        return classic.ekf()
    if name == "autocorr":
        return classic.autocorr()
    return deep_baseline(name, fit_dfs, device)


def evaluate(det, sp, out):
    flights = (
        [(f, "healthy") for f in sp.get("test_healthy", [])]
        + [(f, "anom") for f in sp.get("test_anom", [])]
        + [(f, "other") for f in sp.get("test_other", [])]
    )
    ev = sp.get("event_class", {})
    per, wins = [], []
    for fid, kind in flights:
        r = info(fid)
        W = det.detect(load_flight(fid))
        if len(W) == 0:
            continue
        tin = r.rc_t_inject if kind != "healthy" and np.isfinite(r.rc_t_inject) else np.nan
        tend = r.rc_t_end_inject if kind != "healthy" and np.isfinite(r.rc_t_end_inject) else np.nan
        W["flight_id"] = fid
        W["kind"] = kind
        W["y"] = label_windows(W, tin, tend)
        wins.append(W)
        per.append(per_flight_record(W, r, kind, fid, det.step_s, event_class=ev.get(fid)))
    o = os.path.join(out, det.name, "detect")
    os.makedirs(o, exist_ok=True)
    PF = pd.DataFrame(per)
    WA = pd.concat(wins, ignore_index=True)
    PF.to_csv(os.path.join(o, "per_flight.csv"), index=False)
    WA[["flight_id", "kind", "t_start", "t_end", "s", "z", "alarm", "y"]].to_parquet(os.path.join(o, "windows.parquet"))
    S = summarize(WA, PF, det.step_s, det.drift, det.hold, det.h)
    json.dump(S, open(os.path.join(o, "summary.json"), "w"), indent=1, default=float)
    return S


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True)
    ap.add_argument("--theta", default=None, help="least-squares theta (sigma3 only)")
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--max-cal-flights", type=int, default=2000)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    sp = load_split(a.split)
    fit_dfs = [d for d in (healthy_part(load_flight(f)) for f in sp["fit"]) if len(d) > 300]
    cal_dfs = [d for d in (healthy_part(load_flight(f)) for f in sp["cal"]) if len(d) > 300][: a.max_cal_flights]
    print(f"{a.split}: {len(fit_dfs)} fit flights, {len(cal_dfs)} calibration flights", flush=True)
    for name in a.methods:
        if os.path.exists(os.path.join(a.out, name, "detect", "summary.json")):
            print("exists", name)
            continue
        det = build(name, fit_dfs, a.theta, a.device)
        det.calibrate(cal_dfs)
        os.makedirs(os.path.join(a.out, name), exist_ok=True)
        if getattr(det, "model", None) is not None:
            torch.save(det.model.state_dict(), os.path.join(a.out, name, "model.pt"))
        json.dump(
            {**det.info, "split": a.split, "method": name, "L": det.L, "fixed_3sigma": det.fixed},
            open(os.path.join(a.out, name, "detector.json"), "w"),
            indent=1,
            default=float,
        )
        S = evaluate(det, sp, a.out)
        print(
            f"{name}: false alarms {S['far_all_neg_per_h']:.2f} / h, detected within 30 s "
            f"{S['delay_alarm_all']['detected_30s_frac']:.3f} ({time.time() - t0:.0f} s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
