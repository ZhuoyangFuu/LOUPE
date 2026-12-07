"""Two-level response to a LOUPE alarm, offline from the stored window scores.

    level 1 (alert)    every alarm of the CUSUM at the calibrated threshold (drift 3, reset and 5 s hold-off)
    level 2 (confirm)  an alarm that follows an earlier alarm of the same flight within T seconds, i.e. the evidence
                       built up to the threshold again after the reset

T = 10 s (5 s hold-off + 5 s to rebuild); 15 and 20 s as sensitivity. Per condition: detection within 30 s and false
alarms per hour at both levels, and the median time from alert to confirmation. Level 1 equals the calibrated LOUPE
row of results/calibrated.csv.

Output: <out>/response.csv, <out>/response.txt

Example:
    python scripts/analysis/response.py --out results
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from loupe.data import info
from loupe.eval.methods import HEAD_DRIFT, METHODS, conditions, head_channels
from loupe.eval.protocol import GRID, HOLD, STEP_S, calibrated_index, calibration_counts

TS = (10.0, 15.0, 20.0)


def alarms_at(z, h, drift=HEAD_DRIFT, hold=HOLD):
    c, wait, A = 0.0, 0, np.zeros(len(z), bool)
    for t, zt in enumerate(z):
        if wait > 0:
            wait -= 1
            c = 0.0
            continue
        c = max(0.0, c + zt - drift)
        if c > h:
            A[t] = True
            c = 0.0
            wait = hold
    return A


def confirmed(times, T):
    """Indices of alarms that follow another alarm within T seconds."""
    return [i for i in range(1, len(times)) if times[i] - times[i - 1] <= T]


def condition_row(cond, splits):
    td = cond in ("DragonFly", "HoverFly")
    hours, a1, d1 = 0.0, 0, []
    a2 = {T: 0 for T in TS}
    d2 = {T: [] for T in TS}
    lag = {T: [] for T in TS}
    for s in splits:
        zc, W, zv = head_channels(s, *METHODS["LOUPE"])
        h = GRID[calibrated_index(*calibration_counts(zc, HEAD_DRIFT))]
        for fid, ix in W.groupby("flight_id", sort=False).indices.items():
            g = W.iloc[ix]
            kind = g.kind.iloc[0]
            r = info(fid)
            te = g.t_end.to_numpy()
            A = alarms_at(zv[ix], h)
            tin = r.rc_t_inject if kind != "healthy" and np.isfinite(r.rc_t_inject) else np.nan
            tend = r.rc_t_end_inject if kind != "healthy" and np.isfinite(r.rc_t_end_inject) else np.nan
            pre = te < tin if np.isfinite(tin) else np.ones(len(te), bool)
            if kind == "healthy" or not td:
                tp = te[pre & A]
                hours += pre.sum() * STEP_S / 3600
                a1 += len(tp)
                for T in TS:
                    a2[T] += len(confirmed(tp, T))
            if np.isfinite(tin) and kind == "anom":
                post = (te >= tin) & (te <= (tend if np.isfinite(tend) else np.inf))
                ta = te[post & A]
                d1.append(ta[0] - tin if len(ta) else np.inf)
                for T in TS:
                    ci = confirmed(ta, T)
                    d2[T].append(ta[ci[0]] - tin if ci else np.inf)
                    if ci and ta[0] - tin <= 30:
                        lag[T].append(ta[ci[0]] - ta[0])
    row = dict(condition=cond, n=len(d1), hours=hours, det1=np.mean(np.array(d1) <= 30), fa1=a1 / hours, alarms1=a1)
    for T in TS:
        d = np.array(d2[T])
        row.update(
            {
                f"det2_T{T:g}": np.mean(d <= 30),
                f"fa2_T{T:g}": a2[T] / hours,
                f"alarms2_T{T:g}": a2[T],
                f"lag_T{T:g}": float(np.median(lag[T])) if lag[T] else np.nan,
            }
        )
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, lines = [], []
    for cond, splits in conditions().items():
        r = condition_row(cond, splits)
        rows.append(r)
        lines.append(
            f"{cond:26s} alert {100 * r['det1']:5.1f} % / {r['fa1']:5.2f} per h | "
            + " | ".join(
                f"T {T:g} s: {100 * r[f'det2_T{T:g}']:5.1f} % / {r[f'fa2_T{T:g}']:5.2f} per h, "
                f"lag {r[f'lag_T{T:g}']:.1f} s"
                for T in TS
            )
        )
        print(lines[-1], flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(a.out, "response.csv"), index=False)
    H = D.hours.sum()
    for T in TS:
        k = f"{T:g}"
        lines.append(
            f"T = {k} s: mean detection {100 * D.det1.mean():.1f} -> {100 * D[f'det2_T{k}'].mean():.1f} %, "
            f"pooled false alarms {D.alarms1.sum() / H:.2f} -> {D[f'alarms2_T{k}'].sum() / H:.2f} per h"
        )
    open(os.path.join(a.out, "response.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[-len(TS) :]))


if __name__ == "__main__":
    main()
