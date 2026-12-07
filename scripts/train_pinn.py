"""Train one PINN member: physics parameters theta and the residual network g_phi, on the healthy part of the fit (or
calibration) flights of a split.

A fifth of the training dates (real flights with at least 4 dates) or a sixth of the flights is held out for early
stopping; the member seed picks the held-out part and the initialisation. LOUPE uses 5 members (seeds 0-4), combined
by ensemble_pinn.py.

Output: <out>/theta_s<seed>[_cal].json, gphi_s<seed>[_cal].pt (+ .json sidecar), train_s<seed>[_cal].json

Example:
    python scripts/train_pinn.py --split R0_f0 --theta runs/R0_f0/physics/theta_tied.json --flights fit --seed 0 \
        --beta 1 --freeze-aero --out runs/R0_f0/pinn
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loupe.data import load_split
from loupe.learn.pinn import train_pinn
from loupe.learn.residual_net import save_gphi
from loupe.learn.windows import KEYS, flight_windows
from loupe.physics.phys_model import Theta, predict

MAX_FLIGHTS = 600


def holdout_mask(A, fids, rng):
    """Held-out windows for early stopping: whole dates on real flights, whole flights otherwise."""
    dates = np.unique(A["date"])
    if str(fids[0]).startswith("Real_") and len(dates) >= 4:
        hold = rng.choice(dates, max(1, int(round(0.2 * len(dates)))), replace=False)
        return np.isin(A["date"], hold), [str(h) for h in hold]
    fl = np.unique(A["fid"])
    hold = rng.choice(fl, max(1, len(fl) // 6), replace=False)
    return np.isin(A["fid"], hold), int(len(hold))


def residual_scales(tr, th0):
    """Physics residual scales on the training windows: raw, within-window (mean removed) and band-passed torque."""
    flat = lambda k: tr[k].reshape(-1, tr[k].shape[-1])
    r0 = flat("y") - predict(flat("vb"), flat("w"), flat("u"), th0)
    sig = r0.std(0).astype(np.float32)
    rw = r0.reshape(tr["y"].shape)
    sig_w = (rw - rw.mean(1, keepdims=True)).reshape(-1, 6).std(0).astype(np.float32)
    rbp = flat("by") - predict(flat("bvb"), flat("bw"), flat("bu"), th0)[:, 3:]
    return sig, sig_w, rbp.std(0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True)
    ap.add_argument("--theta", required=True, help="least-squares theta the member starts from")
    ap.add_argument("--flights", default="fit", choices=["fit", "cal"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--beta", type=float, default=1.0, help="weight of the network-size penalty (1 real, 0.1 simulated)"
    )
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--freeze-aero", action="store_true", help="keep the aerodynamic moment of the input theta")
    ap.add_argument("--no-bp", action="store_true", help="ablation: fit the torque terms on the raw residual")
    ap.add_argument(
        "--input-mode",
        default="state",
        choices=["state", "full"],
        help="network input: vehicle state, or state and motor commands (ablation)",
    )
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)

    fids = list(load_split(a.split)[a.flights])
    if len(fids) > MAX_FLIGHTS:
        fids = list(np.random.default_rng(0).choice(fids, MAX_FLIGHTS, replace=False))
    th0 = Theta.load(a.theta)
    parts = [p for p in (flight_windows(f, th0, input_mode=a.input_mode) for f in fids) if p is not None]
    A = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    vm, hold = holdout_mask(A, fids, np.random.default_rng(a.seed))
    tr = {k: A[k][~vm] for k in KEYS}
    va = {k: A[k][vm] for k in KEYS}
    sig, sig_w, sig_bp = residual_scales(tr, th0)

    th, net, hist = train_pinn(
        tr,
        va,
        th0,
        sig,
        sig_w,
        sig_bp,
        a.beta,
        epochs=a.epochs,
        seed=a.seed,
        device=a.device,
        no_bp=a.no_bp,
        input_mode=a.input_mode,
        freeze_aero=a.freeze_aero,
    )
    name = f"s{a.seed}" + ("_cal" if a.flights == "cal" else "")
    th.save(
        os.path.join(a.out, f"theta_{name}.json"),
        extra={
            "pinn": {
                "beta": a.beta,
                "best_epoch": hist["best_epoch"],
                "flights": a.flights,
                "no_bp": a.no_bp,
                "input_mode": a.input_mode,
                "freeze_aero": a.freeze_aero,
            }
        },
    )
    save_gphi(net, os.path.join(a.out, f"gphi_{name}.pt"))
    info = {
        "split": a.split,
        "flights": a.flights,
        "n_flights": len(parts),
        "n_train_windows": int((~vm).sum()),
        "n_val_windows": int(vm.sum()),
        "holdout": hold,
        "sigma": sig.tolist(),
        "sigma_w": sig_w.tolist(),
        "sigma_bp": sig_bp.tolist(),
        "beta": a.beta,
        "history": hist,
        "elapsed_s": time.time() - t0,
    }
    json.dump(info, open(os.path.join(a.out, f"train_{name}.json"), "w"), indent=1, default=float)
    print(f"member {name}: best epoch {hist['best_epoch']}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
