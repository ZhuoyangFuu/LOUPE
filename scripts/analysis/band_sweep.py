"""Closed-loop bias of the torque gains: least squares only (no network, no detector), healthy fit flights.

For every torque axis k the regression is wdot_k ~ b_k D_k - r_k w_k (D = commanded differential thrust), with
  * a band (lo, hi) applied to all signals (lo = 0: low-pass at hi only; hi = 0: high-pass at lo only);
  * raw signals, raw plus a per-flight intercept, raw plus the quasi-steady aero moment, both, and raw with the mean of
    every 1 s block removed.
Check of the derivation (one regressor, no damping): if the trim cancels an unmodelled slow moment and the rest of the
command drives the motion, b_raw / b = (power of D above 0.5 Hz) / (power of D); both sides are printed.

Output: <out>/band_sweep.csv, <out>/band_bias.csv

Example:
    python scripts/analysis/band_sweep.py --out results
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from loupe.data import load_flight, load_split, run_dir, splits_dir
from loupe.physics.allocation import SIGN_QUAD_X
from loupe.physics.fit_theta import arrays_from_table
from loupe.physics.phys_model import Theta, thrust

FS = 100.0
LOS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
HIS = [8.0, 4.0, 15.0, 0.0]


def datasets():
    td = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(splits_dir(), "TD_*.json")))
    return {
        "RflyMAD real": "R0_f0",
        "PX4 SIL": "S4",
        "PX4 HIL": "H4",
        "DragonFly": next(s for s in td if "DragonFly" in s),
        "HoverFly": next(s for s in td if "HoverFly" in s),
    }


def filt(x, lo, hi):
    if lo == 0 and hi == 0:
        return x
    if lo == 0:
        b, a = butter(2, hi / (FS / 2))
    elif hi == 0:
        b, a = butter(2, lo / (FS / 2), btype="high")
    else:
        b, a = butter(2, [lo / (FS / 2), hi / (FS / 2)], btype="band")
    return filtfilt(b, a, x, axis=0)


def flights(split):
    th = Theta.load(run_dir(split, "physics", "theta_tied.json"))
    pre = dict(fc_hz=th.fc_hz or None, u_tau_s=th.u_tau_s or None, u_fc_hz=th.u_fc_hz or None)
    out = []
    for fid in load_split(split)["fit"]:
        d = load_flight(fid)
        m = d.inflight.to_numpy().astype(bool) & (d.label.to_numpy() == 0)
        if np.isfinite(d.t_rel.to_numpy()).any():
            m &= d.t_rel.to_numpy() < -2.0
        if m.sum() < 500 or len(d) < 300:
            continue
        m &= d.t.to_numpy() > d.t[m].iloc[0] + 2.0
        vb, w, u, y = arrays_from_table(d, None, pre)
        out.append((thrust(u, th, vb[:, 2]) @ SIGN_QUAD_X.T, w, y[:, 3:], vb, m))
    return out


def block_demean(xs, F):
    """Healthy samples of each flight with the mean of every 1 s block (100 samples) removed."""
    out = []
    for x, (*_, m) in zip(xs, F):
        z = x[m]
        e = np.r_[np.arange(0, len(z), 100), len(z)]
        n = np.diff(e)
        out.append(z - np.repeat(np.add.reduceat(z, e[:-1]) / n, n))
    return np.concatenate(out)


def ls(cols, y):
    return np.linalg.lstsq(np.column_stack(cols), y, rcond=None)[0]


def sweep(name, F):
    rows = []
    for lo in LOS:
        for hi in HIS:
            if (lo == 0 and hi == 0) or lo >= hi > 0:
                continue
            X = np.concatenate([filt(np.column_stack([D, w, y]), lo, hi)[m] for D, w, y, v, m in F])
            for k in range(3):
                b, r = ls([X[:, k], -X[:, 3 + k]], X[:, 6 + k])
                rows.append(dict(data=name, lo=lo, hi=hi, axis="rpy"[k], b=b, r=r))
    cat = lambda f: np.concatenate([f(*x) for x in F])
    for k in range(3):
        Dk, wk, yk = (
            cat(lambda D, w, y, v, m: D[m, k]),
            cat(lambda D, w, y, v, m: w[m, k]),
            cat(lambda D, w, y, v, m: y[m, k]),
        )
        I = np.zeros((len(Dk), len(F)))
        o = 0
        for i, (*_, m) in enumerate(F):
            I[o : o + int(m.sum()), i] = 1
            o += int(m.sum())
        aero = cat(lambda D, w, y, v, m: v[m, 1] if k == 0 else (v[m, 0] if k == 1 else np.zeros(int(m.sum()))))
        add = lambda variant, b: rows.append(dict(data=name, lo=-1, hi=-1, variant=variant, axis="rpy"[k], b=b))
        add("raw", ls([Dk, -wk], yk)[0])
        add("raw + per-flight bias", ls([Dk, -wk, I], yk)[0])
        if k < 2:
            add("raw + aero moment", ls([Dk, -wk, aero], yk)[0])
            add("raw + aero + per-flight bias", ls([Dk, -wk, aero, I], yk)[0])
        add(
            "raw, 1 s block mean removed",
            ls(
                [block_demean([D[:, k] for D, *_ in F], F), -block_demean([w[:, k] for D, w, *_ in F], F)],
                block_demean([y[:, k] for D, w, y, *_ in F], F),
            )[0],
        )
        Dlo = cat(lambda D, w, y, v, m: (D[:, k] - filt(D[:, k], 0, 0.5))[m])
        Db = cat(lambda D, w, y, v, m: filt(D[:, k], 0.5, 8.0)[m])
        yb = cat(lambda D, w, y, v, m: filt(y[:, k], 0.5, 8.0)[m])
        b_raw1, b_bp1 = (Dk @ yk) / (Dk @ Dk), (Db @ yb) / (Db @ Db)
        rows.append(
            dict(
                data=name,
                lo=-2,
                hi=-2,
                variant="derivation",
                axis="rpy"[k],
                b=b_raw1 / b_bp1,
                pred=(Dlo @ Dlo) / (Dk @ Dk),
                b_raw1=b_raw1,
                b_bp1=b_bp1,
            )
        )
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    R = []
    for name, split in datasets().items():
        F = flights(split)
        print(name, len(F), "flights", f"{sum(int(m.sum()) for *_, m in F) / FS / 3600:.2f} h", flush=True)
        R += sweep(name, F)
    R = pd.DataFrame(R)
    os.makedirs(a.out, exist_ok=True)
    R.to_csv(os.path.join(a.out, "band_sweep.csv"), index=False)
    ref = R[(R.lo == 0.5) & (R.hi == 8.0)].set_index(["data", "axis"]).b
    S = R[R.lo >= 0].copy()
    S["rel"] = S.b / [ref[(d, x)] for d, x in zip(S.data, S.axis)]
    pd.set_option("display.width", 250)
    for hi in HIS:
        print(f"\nGain relative to the 0.5-8 Hz band, upper edge {hi or 'none'} Hz (mean of roll/pitch | yaw)")
        T = S[S.hi == hi]
        T = (
            T.assign(ax=np.where(T.axis == "y", "yaw", "rp"))
            .groupby(["lo", "data", "ax"])
            .rel.mean()
            .unstack(["data", "ax"])
        )
        print(T.round(2).to_string())
    V = R[R.lo == -1].copy()
    V["rel"] = V.b / [ref[(d, x)] for d, x in zip(V.data, V.axis)]
    print("\nRaw variants, gain / band-limited gain")
    print(V.pivot_table(index="variant", columns=["data", "axis"], values="rel").round(2).to_string())
    print("\nDerivation check: measured b_raw / b_bp vs predicted power share above 0.5 Hz")
    print(R[R.lo == -2][["data", "axis", "b", "pred"]].round(3).to_string(index=False))
    V.to_csv(os.path.join(a.out, "band_bias.csv"), index=False)


if __name__ == "__main__":
    main()
