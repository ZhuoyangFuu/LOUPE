"""Combine PINN members into the ensemble used by the detector: theta = member mean of the trained parameters, g_phi =
member mean of the network corrections.

Output: <pinn-dir>/theta_ens[_cal].json, gphi_ens[_cal].pt

Example:
    python scripts/ensemble_pinn.py --pinn-dir runs/R0_f0/pinn --k 5
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loupe.learn.pinn import TRAIN
from loupe.learn.residual_net import EnsembleResidualNet, load_gphi, save_gphi
from loupe.physics.phys_model import Theta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pinn-dir", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--cal", action="store_true", help="members trained on the calibration flights")
    a = ap.parse_args()
    tag = "_cal" if a.cal else ""
    D = a.pinn_dir
    ths = [Theta.load(os.path.join(D, f"theta_s{k}{tag}.json")) for k in range(a.k)]
    members = [load_gphi(os.path.join(D, f"gphi_s{k}{tag}.pt")) for k in range(a.k)]
    P = np.array([[getattr(t, n) for n in TRAIN] for t in ths])
    th = ths[0]
    for n, v in zip(TRAIN, P.mean(0)):
        setattr(th, n, float(v))
    spread = dict(zip(TRAIN, np.round(P.std(0) / (np.abs(P.mean(0)) + 1e-9), 4).tolist()))
    print("member spread of theta (sd / |mean|):", spread)
    save_gphi(EnsembleResidualNet(members), os.path.join(D, f"gphi_ens{tag}.pt"))
    th.save(os.path.join(D, f"theta_ens{tag}.json"), extra={"ensemble": {"k": a.k, "theta_member_spread": spread}})
    print("->", os.path.join(D, f"theta_ens{tag}.json"))


if __name__ == "__main__":
    main()
