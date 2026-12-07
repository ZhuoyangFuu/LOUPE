"""Power spectra of the measured angular acceleration and of the one predicted from the motor commands (tied
least-squares model, no network), averaged over the first 12 healthy test flights of RflyMAD real, new days (R0_f0).
Input of Fig. 3(a).

Output: <out>/roll_spectrum.npz (f, wdot, tau, res; each (n_freq, 3) for roll, pitch, yaw)

Example:
    python scripts/analysis/roll_spectrum.py --out results
"""

import argparse
import os
import sys

import numpy as np
from scipy.signal import welch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from loupe.data import load_flight, load_split, run_dir
from loupe.physics.fit_theta import preprocess
from loupe.physics.phys_model import Theta, predict


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="R0_f0")
    ap.add_argument("--flights", type=int, default=12)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    th = Theta.load(run_dir(a.split, "physics", "theta_tied.json"))
    P = {"res": [], "tau": [], "wdot": []}
    for fid in load_split(a.split)["test_healthy"][: a.flights]:
        d = load_flight(fid)
        m = d.inflight.to_numpy() & (d.label.to_numpy() == 0)
        if m.sum() < 3000:
            continue
        dp = preprocess(d, **th.pre) if th.pre else d
        vb, w = dp[["vb_x", "vb_y", "vb_z"]].to_numpy(float), dp[["w_x", "w_y", "w_z"]].to_numpy(float)
        u = dp[[f"u_{i}" for i in range(4)]].to_numpy(float)
        y = dp[["fb_x", "fb_y", "fb_z", "wdot_x", "wdot_y", "wdot_z"]].to_numpy(float)
        ix = np.flatnonzero(m)
        r = max(np.split(ix, np.flatnonzero(np.diff(ix) > 1) + 1), key=len)  # longest in-flight run
        yhat = predict(vb, w, u, th)
        for k, x in (("res", (y - yhat)[r, 3:]), ("tau", yhat[r, 3:]), ("wdot", y[r, 3:])):
            f, p = welch(x, fs=100, nperseg=1024, axis=0)
            P[k].append(p)
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "roll_spectrum.npz"), f=f, n=len(P["res"]), **{k: np.mean(v, 0) for k, v in P.items()})
    print("flights", len(P["res"]))


if __name__ == "__main__":
    main()
