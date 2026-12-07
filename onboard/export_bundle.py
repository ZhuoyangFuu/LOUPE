"""Export the trained LOUPE detector of one split for the on-board engine (run on the workstation, needs torch).

Reads runs/<split>/detectors/loupe and runs/<split>/heads/loupe (with its saved nets) and writes
    bundle/<split>/detector.json    theta, sigma, mu, solve settings, nuisance statistics, head threshold
    bundle/<split>/calibration.npz  calibration scores of the residual, rotor, nuisance and head channels
    bundle/<split>/gphi.npz         g_phi ensemble weights
    bundle/<split>/heads.npz        weights of the bagged heads
    bundle/<split>/flights.csv      index rows of the test flights (with their kind)
    bundle/<split>/export_check.json  numpy vs torch on one test flight
    data/<split>/<flight_id>.parquet  the test flights, needed columns only

Example:
    python onboard/export_bundle.py --split R0_f0
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from loupe.data import info, load_flight, load_split, run_dir
from loupe.detect.floor import floor_scores
from loupe.detect.pipeline import Detector, resolve
from loupe.head.features import head_inputs
from loupe.head.model import Head
from loupe.learn.residual_net import load_gphi
from loupe.physics.fit_theta import preprocess
from nets import GPhi, HeadStream

DATA_COLS = [
    "t",
    "fb_x",
    "fb_y",
    "fb_z",
    "w_x",
    "w_y",
    "w_z",
    "wdot_x",
    "wdot_y",
    "wdot_z",
    "q_w",
    "q_x",
    "q_y",
    "q_z",
    "vb_x",
    "vb_y",
    "vb_z",
    "u_0",
    "u_1",
    "u_2",
    "u_3",
    "u_pwm_0",
    "u_pwm_1",
    "u_pwm_2",
    "u_pwm_3",
    "voltage_v",
    "vel_test_ratio",
    "pos_test_ratio",
    "hgt_test_ratio",
    "mag_test_ratio",
    "armed",
    "inflight",
    "airframe_mm",
]


def export_gphi(path, out, df_probe):
    m = load_gphi(path).eval()
    assert m.gate_q is None and not m.raw_mean and m.input_mode == "state"
    d = {"k": len(m.members), "x_clip": m.x_clip, "out_bound": m.out_bound, "sigma": m.sigma.numpy()}
    for i, mm in enumerate(m.members):
        lin = [l for l in mm.net if isinstance(l, torch.nn.Linear)]
        d.update({f"m{i}_x_mean": mm.x_mean.numpy(), f"m{i}_x_std": mm.x_std.numpy()})
        d.update({f"m{i}_W{j}": l.weight.detach().numpy() for j, l in enumerate(lin)})
        d.update({f"m{i}_b{j}": l.bias.detach().numpy() for j, l in enumerate(lin)})
    np.savez(out, **d)
    return float(np.abs(m.as_callable()(df_probe) - GPhi(out)(df_probe)).max())


def export_heads(net_dir, out, x_probe):
    S = [torch.load(f, map_location="cpu") for f in sorted(glob.glob(os.path.join(net_dir, "head_s*_k*.pt")))]
    d = {"n_nets": len(S)}
    for j in range(3):
        d[f"c{j}_w"] = np.stack([s[f"c.{j}.weight"].numpy() for s in S])
        d[f"c{j}_b"] = np.stack([s[f"c.{j}.bias"].numpy() for s in S])
    d["o_w"] = np.stack([s["o.weight"].numpy() for s in S])
    d["o_b"] = np.stack([s["o.bias"].numpy() for s in S])
    np.savez(out, **d)
    ref = []
    for s in S:
        net = Head(nf=x_probe.shape[1])
        net.load_state_dict(s)
        net.eval()
        with torch.no_grad():
            ref.append(net(torch.as_tensor(x_probe.T[None]))[0].numpy())
    hs = HeadStream(out)
    got = np.array([hs.step(x)[0] for x in x_probe])
    return float(np.abs(np.mean(ref, 0) - got).max()), len(S)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="R0_f0")
    ap.add_argument("--arm", default="loupe", help="detector arm")
    ap.add_argument("--head", default="loupe")
    a = ap.parse_args()
    base, hdir = run_dir(a.split, "detectors", a.arm), run_dir(a.split, "heads", a.head)
    B, D = os.path.join(HERE, "bundle", a.split), os.path.join(HERE, "data", a.split)
    os.makedirs(B, exist_ok=True)
    os.makedirs(D, exist_ok=True)
    det = Detector.load(base)
    Dj = json.load(open(os.path.join(base, "detector.json")))
    Hj = json.load(open(os.path.join(hdir, "detector.json")))
    sp = load_split(a.split)
    flights = [(f, k) for k in ("healthy", "anom", "other") for f in sp[f"test_{k}"]]
    probe = load_flight(sp["test_anom"][0])
    th = det.th_for(probe)
    out = {
        "split": a.split,
        "theta": th.__dict__,
        "sigma": det.sigma.tolist(),
        "mu": det.mu,
        "arm": det.arm_for(probe),
        "u_source": det.u_source,
        "solve_mode": det.solve_mode,
        "solve_kw": det._solve_kw(),
        "aero": det.aero,
        "yaw_trim": det.yaw_trim,
        "w_frame": det.w_frame,
        "nu_stats": [np.asarray(x).tolist() for x in det.nu_stats],
        "h": Hj["h"],
        "drift": Hj["drift"],
        "hold": Hj["hold"],
        "tau_win": 40,
        "lam_tau": float(Dj["info"].get("cal_dlam_p99", 0.05)),
        "event_class": sp.get("event_class", {}),
    }
    json.dump(out, open(os.path.join(B, "detector.json"), "w"), indent=1)
    cs = Dj["cal_scores"]
    np.savez(
        os.path.join(B, "calibration.npz"),
        cal_res=np.array(cs["res"]),
        cal_anom=floor_scores(cs["anom"]),
        cal_nuis=np.array(cs["nuis"]),
        cal_head=np.load(os.path.join(hdir, "scores.npz"))["sc"],
    )
    for f, _ in flights:
        load_flight(f)[DATA_COLS].to_parquet(os.path.join(D, f"{f}.parquet"))
    I = pd.DataFrame([info(f) for f, _ in flights])
    I.index.name = "flight_id"
    I["kind"] = [k for _, k in flights]
    I.to_csv(os.path.join(B, "flights.csv"))
    # numpy vs torch on one test flight
    eg = export_gphi(
        resolve(Dj["info"]["gphi"], base), os.path.join(B, "gphi.npz"), preprocess(det.tx(probe), **th.pre)
    )
    F = pd.read_parquet(run_dir(a.split, "features", f"{a.arm}_test.parquet"))
    x = head_inputs(F[F.flight_id == sp["test_anom"][0]], 40)
    eh, n = export_heads(os.path.join(hdir, "nets"), os.path.join(B, "heads.npz"), x)
    chk = {"probe_flight": sp["test_anom"][0], "gphi_max_abs_diff": eg, "head_logit_max_abs_diff": eh, "n_head_nets": n}
    json.dump(chk, open(os.path.join(B, "export_check.json"), "w"), indent=1)
    print(json.dumps(chk, indent=1))


if __name__ == "__main__":
    main()
