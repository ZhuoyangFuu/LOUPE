"""Evaluate every method on every test condition from the stored window scores. Nothing is trained here.

For each method and condition:
    calibrated   detection within 30 s and false alarms per hour at each split's calibrated threshold, with a 95 %
                 interval of the false-alarm rate from a flight bootstrap (TU Delft: also by date)
    curves       the same metrics for one threshold shared by all splits of a condition, over a grid
    matched      highest detection among thresholds whose test false-alarm rate is at most 0.5, 1, 2 or 5 per hour
                 (an oracle threshold set on the test flights: it compares separability, not calibration)
    bootstrap    calibration flights resampled (B = 200): spread of the recalibrated threshold's outcome
Optional analyses (--analyses): maneuver-binned (Mondrian) calibration and the sensitivity of the alarm rule to the
CUSUM drift and hold-off.

Output: <out>/{calibrated,curves,matched,bootstrap,perflight}.csv (+ mondrian.csv, sensitivity.csv)

Example:
    python scripts/evaluate.py --out results
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loupe.data import run_dir
from loupe.detect.conformal import ConformalChannel, fisher_combine
from loupe.eval.methods import BASELINES, BOOT_METHODS, HEAD_DRIFT, METHODS, conditions, head_channels, split_records
from loupe.eval.protocol import (
    GRID,
    STEP_S,
    aggregate,
    calibrated_index,
    calibration_counts,
    cluster_ci,
    cusum_grid,
    flight_records,
)


def run_condition(method, cond, splits, boot, rng, out):
    recs, folds = [], {}
    for fi, s in enumerate(splits):
        res = split_records(method, s)
        if res is None:
            return
        R, f = res
        for r in R:
            r["_fold"] = fi
        recs += R
        folds[fi] = f
    hsel = {k: v["hcal"] for k, v in folds.items()}
    a = aggregate(recs, hsel)
    lo, hi = cluster_ci(recs, hsel, "flight", rng=rng)
    dlo, dhi = cluster_ci(recs, hsel, "date", rng=rng) if cond in ("DragonFly", "HoverFly") else (np.nan, np.nan)
    plo = 0.5 * chi2.ppf(0.025, 2 * a["alarms"]) / a["hours"] if a["alarms"] else 0.0
    out["calibrated"].append(
        dict(
            method=method,
            condition=cond,
            **a,
            h=";".join(f"{v['h']:g}" for v in folds.values()),
            fa_lo_poisson=plo,
            fa_lo_flight=lo,
            fa_hi_flight=hi,
            fa_lo_date=dlo,
            fa_hi_date=dhi,
        )
    )
    for r in recs:
        k = hsel[r["_fold"]]
        out["perflight"].append(
            dict(
                method=method,
                condition=cond,
                fid=r["fid"],
                kind=r["kind"],
                fold=r["_fold"],
                alarms=int(r["al"][k]),
                hours=float(r["hrs"]),
                delay=float(r["delay"][k]),
            )
        )
    for gi in range(len(GRID)):
        out["curves"].append(dict(method=method, condition=cond, h=GRID[gi], **aggregate(recs, gi)))
    if method in BOOT_METHODS and boot:
        for b in range(boot):
            hb = {}
            for k, v in folds.items():
                i = rng.integers(0, len(v["hrs"]), len(v["hrs"]))
                hb[k] = calibrated_index(v["cnt"][i], v["hrs"][i])
            out["bootstrap"].append(dict(method=method, condition=cond, b=b, **aggregate(recs, hb)))
    c = out["calibrated"][-1]
    print(f"{method} | {cond} | det30 {c['det30']:.3f}, FA {c['fa']:.2f} / h", flush=True)


def baseline_rows(rng):
    """Calibrated rows of the baselines from their per-flight tables."""
    rows = []
    for name, d in BASELINES.items():
        for cond, splits in conditions().items():
            fs = [run_dir(s, "baselines", d, "detect", "per_flight.csv") for s in splits]
            if not all(os.path.exists(f) for f in fs):
                continue
            P = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
            A = P[P.kind == "anom"]
            N = P[P.kind == "healthy"] if splits[0].startswith("TD_") else P
            al, hr = N.alarms_pre.to_numpy(float), N.hours_pre.to_numpy(float)
            keep = hr > 0
            lo = 0.0
            if al[keep].sum() > 0:
                i = rng.integers(0, keep.sum(), (2000, keep.sum()))
                lo = float(np.quantile(al[keep][i].sum(1) / hr[keep][i].sum(1), 0.025))
            rows.append(
                dict(
                    method=name,
                    condition=cond,
                    det30=float((A.delay_alarm <= 30).fillna(False).mean()),
                    alarms=int(al.sum()),
                    hours=float(hr.sum()),
                    fa=al.sum() / hr.sum(),
                    n=len(A),
                    fa_lo_flight=lo,
                )
            )
    return rows


def matched(curves):
    rows = []
    for tgt in (0.5, 1.0, 2.0, 5.0):
        for (m, c), g in curves.groupby(["method", "condition"]):
            ok = g[g.fa <= tgt]
            if len(ok):
                r = ok.loc[ok.det30.idxmax()]
                rows.append(dict(method=m, condition=c, fa_max=tgt, det30=r.det30, fa=r.fa, t50=ok.t50.min(), h=r.h))
            else:
                rows.append(dict(method=m, condition=c, fa_max=tgt, det30=0.0, fa=np.nan, t50=np.inf, h=np.nan))
    return pd.DataFrame(rows)


def mondrian(split, edges_q=(0.5, 0.9)):
    """LOUPE with maneuver-binned conformal p-values: head and rotor p-values ranked only against calibration windows
    in the same bin of mean body rate (edges = 50th and 90th percentile of the calibration pool)."""
    Z = np.load(run_dir(split, "heads", "loupe", "scores.npz"))
    sc, sv = Z["sc"], Z["sv"]
    C = pd.read_parquet(run_dir(split, "features", "loupe_calpool.parquet"))
    V = pd.read_parquet(run_dir(split, "features", "loupe_test.parquet"))
    W = pd.read_parquet(run_dir(split, "detectors", "loupe", "detect", "windows.parquet"))
    rc, rv = C.rate.to_numpy(), V.rate.to_numpy()
    e = np.quantile(rc, edges_q)
    bc, bv = np.digitize(rc, e), np.digitize(rv, e)
    pac, pav = C.p_anom.to_numpy(), W.p_anom.to_numpy()
    ph_c, ph_v, pr_c, pr_v = np.ones(len(sc)), np.ones(len(sv)), np.ones(len(sc)), np.ones(len(sv))
    for b in np.unique(bc):
        mc, mv = bc == b, bv == b
        ch = ConformalChannel(sc[mc])
        ph_c[mc], ph_v[mv] = ch.p_value(sc[mc]), ch.p_value(sv[mv])
        cr = ConformalChannel(-pac[mc])  # rank the rotor p-value (monotone in the rotor score)
        pr_c[mc], pr_v[mv] = cr.p_value(-pac[mc]), cr.p_value(-pav[mv])
    zc = -np.log(np.clip(fisher_combine([ph_c, pr_c])[1], 1e-300, 1))
    zv = -np.log(np.clip(fisher_combine([ph_v, pr_v])[1], 1e-300, 1))
    groups = [ix for _, ix in C.groupby("flight_id", sort=False).indices.items()]
    return [zc[g] for g in groups], W, zv, float(np.mean(bv == len(e)))


def run_mondrian(out):
    for cond, splits in conditions().items():
        recs, folds, top = [], {}, []
        for fi, s in enumerate(splits):
            if not os.path.exists(run_dir(s, "heads", "loupe", "scores.npz")):
                break
            zc, W, zv, frac = mondrian(s)
            cnt, hrs = calibration_counts(zc, HEAD_DRIFT)
            for r in flight_records(W, zv, HEAD_DRIFT, s.startswith("TD_")):
                r["_fold"] = fi
                recs.append(r)
            folds[fi] = calibrated_index(cnt, hrs)
            top.append(frac)
        else:
            out["mondrian"].append(
                dict(
                    method="LOUPE, maneuver-binned calibration",
                    condition=cond,
                    **aggregate(recs, folds),
                    test_frac_top=float(np.mean(top)),
                )
            )


def run_sensitivity(out):
    """LOUPE with CUSUM drift in {2, 3, 4} and hold-off in {2.5, 5, 10} s, each calibrated as the default."""
    for cond, splits in conditions().items():
        if not all(os.path.exists(run_dir(s, "heads", "loupe", "scores.npz")) for s in splits):
            continue
        data = [(s, *head_channels(s, "loupe", "loupe", "fisher")) for s in splits]
        for drift in (2.0, 3.0, 4.0):
            for hold in (5, 10, 20):
                recs, folds = [], {}
                for fi, (s, zc, W, zv) in enumerate(data):
                    cnt = np.array([cusum_grid(z, GRID, drift, hold).sum(0) for z in zc])
                    hrs = np.array([len(z) * STEP_S / 3600 for z in zc])
                    for r in flight_records(W, zv, drift, s.startswith("TD_"), hold=hold):
                        r["_fold"] = fi
                        recs.append(r)
                    folds[fi] = calibrated_index(cnt, hrs)
                out["sensitivity"].append(
                    dict(condition=cond, drift=drift, hold_s=hold * STEP_S, **aggregate(recs, folds))
                )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--methods", nargs="*", default=None, help="subset of methods (default: all with runs)")
    ap.add_argument("--analyses", nargs="*", default=[], choices=["mondrian", "sensitivity"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out = {k: [] for k in ("calibrated", "curves", "bootstrap", "perflight", "mondrian", "sensitivity")}
    for m in a.methods or list(METHODS) + ["Physics residual"]:
        rng = np.random.default_rng(0)
        for cond, splits in conditions().items():
            run_condition(m, cond, splits, a.boot, rng, out)
    cal = pd.DataFrame(out["calibrated"] + baseline_rows(np.random.default_rng(0)))
    cal.to_csv(os.path.join(a.out, "calibrated.csv"), index=False)
    curves = pd.DataFrame(out["curves"])
    curves.to_csv(os.path.join(a.out, "curves.csv"), index=False)
    matched(curves).to_csv(os.path.join(a.out, "matched.csv"), index=False)
    for k in ("bootstrap", "perflight"):
        pd.DataFrame(out[k]).to_csv(os.path.join(a.out, f"{k}.csv"), index=False)
    if "mondrian" in a.analyses:
        run_mondrian(out)
        pd.DataFrame(out["mondrian"]).to_csv(os.path.join(a.out, "mondrian.csv"), index=False)
    if "sensitivity" in a.analyses:
        run_sensitivity(out)
        pd.DataFrame(out["sensitivity"]).to_csv(os.path.join(a.out, "sensitivity.csv"), index=False)
    print("->", a.out)


if __name__ == "__main__":
    main()
