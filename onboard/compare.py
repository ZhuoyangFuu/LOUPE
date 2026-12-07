"""Compare a replay run with the offline LOUPE result of the same split (runs/<split>/heads/loupe/detect) and
summarise the latency. Detection metrics use the package's per-flight rule: detection within 30 s of the onset, false
alarms per hour on every negative window (healthy flights and the time before an onset).

Output: <run>/compare.json, <run>/per_flight.csv

Example:
    python onboard/compare.py --run onboard/results/orin_R0_f0_fast
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from loupe.eval.metrics import per_flight_record, poisson_ci


def flight_table(W, I, lam_tau, ev):
    PF = []
    for fid, g in W.groupby("flight_id", sort=False):
        g = g.sort_values("t_end").reset_index(drop=True)
        r = I.loc[fid]
        PF.append(per_flight_record(g, r, r.kind, fid, 0.5, lam_tau=lam_tau, event_class=ev.get(fid)))
    return pd.DataFrame(PF)


def headline(PF):
    A = PF[PF.kind == "anom"]
    delay = A.delay_alarm if "delay_alarm" in A else pd.Series(np.nan, index=A.index)
    det = delay.notna() & (delay <= 30)
    k, hrs = int(PF.alarms_pre.sum()), float(PF.hours_pre.sum())
    return {
        "fault_flights": int(len(A)),
        "detected_30s": int(det.sum()),
        "det30_pct": 100 * float(det.mean()) if len(A) else None,
        "median_delay_s": float(delay[det].median()) if det.any() else None,
        "false_alarms": k,
        "negative_hours": hrs,
        "fa_per_h": k / hrs,
        "fa_ci95": poisson_ci(k, hrs),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--reference", default=None, help="offline windows.parquet (default: the split's LOUPE head)")
    a = ap.parse_args()
    run = json.load(open(os.path.join(a.run, "run.json")))
    sp = run["split"]
    D = json.load(open(os.path.join(HERE, "bundle", sp, "detector.json")))
    if a.reference is None:
        from loupe.data import run_dir

        a.reference = run_dir(sp, "heads", "loupe", "detect", "windows.parquet")
    W = pd.read_parquet(os.path.join(a.run, "windows.parquet"))
    R = pd.read_parquet(a.reference)
    R = R[R.flight_id.isin(set(W.flight_id))]
    I = pd.read_csv(os.path.join(HERE, "bundle", sp, "flights.csv"), low_memory=False).set_index("flight_id")
    PFn, PFr = (flight_table(x, I, D["lam_tau"], D["event_class"]) for x in (W, R))
    PFn.to_csv(os.path.join(a.run, "per_flight.csv"), index=False)
    m = W.merge(R, on=["flight_id", "t_end"], suffixes=("", "_ref"), how="inner")
    win = {
        "windows_run": int(len(W)),
        "windows_reference": int(len(R)),
        "windows_matched": int(len(m)),
        "alarm_agreement": float((m.alarm == m.alarm_ref).mean()),
    }
    for c in ("s_res", "s_anom", "p_anom", "p_head", "z"):
        if f"{c}_ref" in m:
            win[f"{c}_max_abs_diff"] = float(np.abs(m[c] - m[f"{c}_ref"]).max())
    lat = {
        k: float(W[f"ms_{k}"].median())
        for k in ("prep", "gphi", "physics", "qp", "pvals", "head", "cusum", "total")
        if f"ms_{k}" in W
    }
    out = {
        "split": sp,
        "run": headline(PFn),
        "reference": headline(PFr),
        "windows": win,
        "median_ms": lat,
        "p99_ms_total": float(W.ms_total.quantile(0.99)) if "ms_total" in W else None,
    }
    json.dump(out, open(os.path.join(a.run, "compare.json"), "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
