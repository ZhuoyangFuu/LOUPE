"""Smallest rotor loss the rotor solve reports, against the bound of the yaw nuisance. Nothing is trained.

Healthy test flights of RflyMAD real, new days (R0_f0-f2), each fold with its own LOUPE detector. For every 1 s window
the residual of a compensated, steady rotor loss is added as G delta (column i of G = predicted output change for a
loss of rotor i, delta_i = -eta): the shift that stays in the residual after the autopilot has compensated the loss.
The window is solved with the calibrated bounds and with the yaw-moment bound halved and doubled; the floored rotor
score is compared with the 99th percentile of the healthy windows under the same bound. Reported per bound: share of
windows above that percentile for one rotor (random per window) and two rotors (random pair).

Output: <out>/nuisance_bound.csv

Example:
    python scripts/analysis/nuisance_bound.py --out results
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from loupe.data import load_flight, run_dir
from loupe.detect.channels import make_windows, nuisance_columns, residual_samples
from loupe.detect.floor import floor_scores
from loupe.detect.pipeline import Detector
from loupe.physics.fit_theta import arrays_from_table
from loupe.physics.joint_solve import joint_solve
from loupe.physics.nuisance_map import G_matrix

ETAS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4)
FACTORS = (0.5, 1.0, 2.0)
FOLDS = ("R0_f0", "R0_f1", "R0_f2")


def windows_of(det, fid):
    df = det.tx(load_flight(fid))
    th = det.th_for(df)
    r = residual_samples(df, th, det.g)
    vb, w, u, _ = arrays_from_table(df, pre=th.pre)
    N = nuisance_columns(df, u, vb, th, det.arm_for(df), det.aero, det.yaw_trim, det.w_frame)
    G = G_matrix(u, th, vb[:, 2])
    st = make_windows(len(df), det.L, det.eval_stride)
    infl = df.inflight.to_numpy()
    st = np.array([s for s in st if infl[s : s + det.L].all()], int)
    if not len(st):
        return None
    ix = st[:, None] + np.arange(det.L)
    return r[ix], N[ix], G[ix]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for f in FOLDS:
        d = run_dir(f, "detectors", "loupe")
        det = Detector.load(d)
        kw0 = det._solve_kw()
        W = pd.read_parquet(os.path.join(d, "detect", "windows.parquet"))
        parts = [
            p for p in (windows_of(det, x) for x in W.loc[W.kind == "healthy", "flight_id"].unique()) if p is not None
        ]
        R, N, G = (np.concatenate([p[i] for p in parts]) for i in range(3))
        n = len(R)
        i1 = rng.integers(0, 4, n)
        i2 = (i1 + rng.integers(1, 4, n)) % 4
        g1 = G[np.arange(n), :, :, i1]
        g2 = g1 + G[np.arange(n), :, :, i2]
        for fac in FACTORS:
            kw = dict(kw0, yaw_max=kw0["yaw_max"] * fac)
            solve = lambda r: floor_scores(
                joint_solve(r, N, G, det.sigma, mu=det.mu, mode=det.solve_mode, **kw)["s_anom"]
            )
            thr = float(np.quantile(solve(R), 0.99))
            for eta in ETAS:
                rows.append(
                    dict(
                        fold=f,
                        yaw_factor=fac,
                        eta=eta,
                        n=n,
                        thr99=thr,
                        single=float(np.mean(solve(R - eta * g1) > thr)),
                        pair=float(np.mean(solve(R - eta * g2) > thr)),
                    )
                )
            print(
                f, fac, [(r["eta"], round(r["single"], 2), round(r["pair"], 2)) for r in rows[-len(ETAS) :]], flush=True
            )
    D = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    D.to_csv(os.path.join(a.out, "nuisance_bound.csv"), index=False)
    P = (
        D.groupby(["yaw_factor", "eta"])
        .apply(
            lambda g: pd.Series({"single": np.average(g.single, weights=g.n), "pair": np.average(g.pair, weights=g.n)})
        )
        .unstack(0)
    )
    print(P.round(2).to_string())


if __name__ == "__main__":
    main()
