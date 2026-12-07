"""Train the evidence head of a split and evaluate its alarm on the test flights.

Training data (the head never sees a test flight):
    real flights (RflyMAD real, TU Delft)  the split's fit and calibration flights, K = 4 folds by date; a calibration
                                           window is scored by the net that did not see its date, a test window by
                                           the mean over the K nets
    simulated flights (SIL, HIL)           the validation flights of S4 / H4 (for S2s / H2s: their hover and waypoint
                                           flights), K = 5 folds by flight; calibration pool and test windows by the
                                           mean over the 5 nets
    UAV-SEAD                               the RflyMAD real training flights of R0_f0-2, K = 5 folds by flight
Every seed trains its own nets; the bag score is the mean logit over seeds.

Alarm: the conformal p-value of the head score (calibrated on the calibration pool) is Fisher-combined with the rotor
channel's p-value, z = -log p, and a CUSUM (drift 3, hold-off 5 s) raises the alarm. The threshold h is the smallest
one with at most 1 false alarm per hour on the calibration pool.

Inputs (--inputs): loupe = all 27, nocmd = 0-17 (no command features), cmdstate = 12-26 (no physics), raw = the 27
standardised raw window summaries (no physics), rawcmd = raw + the 9 command features.

Output in <out>: scores.npz (sc = calibration pool, sv = test windows), detector.json (h), detect/{per_flight.csv,
summary.json, windows.parquet}, nets/head_s<seed>_k<fold>.pt (every trained net, for the on-board engine).

Example:
    python scripts/train_head.py --split R0_f0 --arm loupe --out runs/R0_f0/heads/loupe
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS; must be set before CUDA starts

import argparse
import json
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loupe.data import dataset_of_split, info, load_split, run_dir
from loupe.detect.conformal import ConformalChannel, fisher_combine
from loupe.detect.cusum import cusum, threshold_for_far
from loupe.detect.verdict import verdict
from loupe.eval.metrics import per_flight_record, summarize
from loupe.head.features import RAW_COLUMNS, U_MEAN_COLUMNS, cmd_features, head_inputs
from loupe.head.model import WindowTable, fit_head, score_head

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

DRIFT = 3.0
STEP_S = 0.5
HOLD = 10  # windows (5 s)
TARGET_FAR = 1.0  # false alarms per hour on the calibration pool
DATE_FOLDS = 4
FLIGHT_FOLDS = 5
EPOCHS = 30
COLUMNS = {"loupe": list(range(27)), "nocmd": list(range(18)), "cmdstate": list(range(12, 27))}
SEAD_TRAIN_SPLITS = ("R0_f0", "R0_f1", "R0_f2")


def uses_date_folds(split):
    """Real-flight splits with labelled faults on their training dates (RflyMAD real, TU Delft)."""
    return split.startswith("R") or dataset_of_split(split) == "tudelft"


def features_path(split, arm, role):
    return run_dir(split, "features", f"{arm}_{role}.parquet")


def make_inputs(kind, tau_win):
    if kind in COLUMNS:
        cols = COLUMNS[kind]
        return lambda g: head_inputs(g, tau_win)[:, cols]
    if kind == "raw":
        return lambda g: g[RAW_COLUMNS].to_numpy(np.float32)
    if kind == "rawcmd":
        return lambda g: np.hstack(
            [g[RAW_COLUMNS].to_numpy(np.float32), cmd_features(g[U_MEAN_COLUMNS].to_numpy(), tau_win)]
        )
    raise ValueError(kind)


def table(split, arm, role, inputs):
    return WindowTable(pd.read_parquet(features_path(split, arm, role)), inputs)


def standardise(items, *tables):
    """Scale every input by the mean and std of the training windows (raw-signal heads)."""
    A = np.concatenate([x for x, _ in items])
    mu, sd = A.mean(0), A.std(0) + 1e-6
    for T in tables:
        T.x = [(x - mu) / sd for x in T.x]
    return [((x - mu) / sd, c) for x, c in items]


def save_net(net, save, seed, k):
    if save:
        os.makedirs(save, exist_ok=True)
        torch.save(
            {n: v.detach().cpu() for n, v in net.state_dict().items()}, os.path.join(save, f"head_s{seed}_k{k}.pt")
        )


def date_fold_scores(P, C, V, seed, device, save=None):
    """One seed, K folds by date over the training pool P."""
    date = lambda f: str(info(f).date)
    dates = sorted({date(f) for f in P.fid})
    np.random.default_rng(seed).shuffle(dates)
    fold = {d: i % DATE_FOLDS for i, d in enumerate(dates)}
    pf = np.array([fold[date(f)] for f in P.fid])
    sc, sv = np.zeros(len(C.W)), np.zeros(len(V.W))
    for k in range(DATE_FOLDS):
        net = fit_head([it for it, q in zip(P.items(), pf) if q != k], seed * 10 + k, device, EPOCHS)
        save_net(net, save, seed, k)
        s = score_head(net, C, device)
        for f, ix in zip(C.fid, C.ix):
            if fold[date(f)] == k:
                sc[ix] = s[ix]
        sv += score_head(net, V, device) / DATE_FOLDS
    return sc, sv


def flight_fold_scores(item, flights, C, V, seed, device, save=None):
    """One seed, K folds by flight over the training flights; pool and test by the mean over the K nets."""
    fl = np.array(flights)
    np.random.default_rng(seed).shuffle(fl)
    sc, sv = np.zeros(len(C.W)), np.zeros(len(V.W))
    for k, ho in enumerate(np.array_split(fl, FLIGHT_FOLDS)):
        held = set(ho)
        net = fit_head([item[f] for f in fl if f not in held], seed * 10 + k, device, EPOCHS)
        save_net(net, save, seed, k)
        sc += score_head(net, C, device) / FLIGHT_FOLDS
        sv += score_head(net, V, device) / FLIGHT_FOLDS
    return sc, sv


def flight_pool(split, arm, inputs):
    """Training flights of the flight-fold splits: {flight id: (inputs, classes)} and the training list."""
    item = {}
    if dataset_of_split(split) == "sead":
        for s in SEAD_TRAIN_SPLITS:
            T = table(s, arm, "trainpool", inputs)
            for f, it in zip(T.fid, T.items()):
                item.setdefault(f, it)
        return item, sorted(item)
    ref = "H4" if split.startswith("H") else "S4"
    T = table(ref, arm, "val", inputs)
    item = dict(zip(T.fid, T.items()))
    flights = sorted(item)
    if split != ref:  # new-maneuver split: train on the hover and waypoint flights only
        flights = [f for f in flights if info(f).status in ("hover", "waypoint")]
    return item, flights


def evaluate_alarm(split, base, sp, C, V, sc, sv, out, alarm):
    """Calibrates h on the calibration pool, runs the CUSUM on the test windows and writes the detect outputs."""
    ch = ConformalChannel(sc)
    pc, pv = ch.p_value(sc), ch.p_value(sv)
    W = pd.read_parquet(os.path.join(base, "detect", "windows.parquet"))
    assert (
        len(W) == len(V.W)
        and (W.t_end.to_numpy() == V.W.t_end.to_numpy()).all()
        and (W.flight_id.to_numpy() == V.W.flight_id.to_numpy()).all()
    ), "test windows do not match the base detector"
    if alarm == "head+rotor":
        _, uc = fisher_combine([pc, C.W.p_anom.to_numpy()])
        _, uv = fisher_combine([pv, W.p_anom.to_numpy()])
    else:
        uc, uv = pc, pv
    zc, zv = -np.log(np.clip(uc, 1e-300, 1)), -np.log(np.clip(uv, 1e-300, 1))
    h, far_cal = threshold_for_far([zc[ix] for ix in C.ix], STEP_S, DRIFT, TARGET_FAR, HOLD)

    W["z"] = zv
    W["p_head"] = pv
    alarms, cs = np.zeros(len(W), bool), np.zeros(len(W))
    for fid, ix in W.groupby("flight_id", sort=False).indices.items():
        cs[ix], alarms[ix] = cusum(zv[ix], h, DRIFT, HOLD)
    W["alarm"] = alarms
    W["cusum"] = cs
    if alarm == "head+rotor":
        sat = (
            W.groupby("flight_id", sort=False)
            .sat_frac.transform(lambda x: x.rolling(HOLD, min_periods=1).max())
            .to_numpy()
            > 0
        )
        W["sat_flag"] = alarms & sat
        W["verdict"] = verdict(
            alarms, pv, W.p_res, W.get("p_nuis"), W["ekf_ratio_max"] if "ekf_ratio_max" in W else None, None
        )
    else:  # no rotor channel: an alarm is the only verdict
        W["sat_flag"] = False
        W["verdict"] = np.where(alarms, "anomaly", "nominal")

    base_info = json.load(open(os.path.join(base, "detector.json")))["info"]
    lam_tau = float(base_info.get("cal_dlam_p99", 0.05)) if alarm == "head+rotor" else 0.05
    ev = sp.get("event_class", {})
    PF = pd.DataFrame(
        [
            per_flight_record(g, info(fid), g.kind.iloc[0], fid, STEP_S, lam_tau=lam_tau, event_class=ev.get(fid))
            for fid, g in W.groupby("flight_id", sort=False)
        ]
    )
    d = os.path.join(out, "detect")
    os.makedirs(d, exist_ok=True)
    PF.to_csv(os.path.join(d, "per_flight.csv"), index=False)
    W.to_parquet(os.path.join(d, "windows.parquet"))
    S = summarize(W, PF, STEP_S, DRIFT, HOLD, h, sweep_hs=())
    S.update(which="test", drift=DRIFT, alarm=alarm)
    json.dump(S, open(os.path.join(d, "summary.json"), "w"), indent=1, default=float)
    json.dump(
        {
            "h": h,
            "far_cal": far_cal,
            "drift": DRIFT,
            "hold": HOLD,
            "alarm": alarm,
            "base": os.path.relpath(base, out),
            "split": split,
        },
        open(os.path.join(out, "detector.json"), "w"),
        indent=1,
    )
    json.dump(sp, open(os.path.join(out, "splits.json"), "w"))
    return S


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True)
    ap.add_argument("--arm", default="loupe", help="detector arm whose feature tables are read")
    ap.add_argument("--inputs", default="loupe", choices=list(COLUMNS) + ["raw", "rawcmd"])
    ap.add_argument(
        "--alarm",
        default=None,
        choices=["head+rotor", "head"],
        help="default: head+rotor for the physics inputs, head for cmdstate / raw / rawcmd",
    )
    ap.add_argument("--tau", type=int, default=20, help="time constant of the command baseline [s]")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    alarm = a.alarm or ("head+rotor" if a.inputs in ("loupe", "nocmd") else "head")
    if os.path.exists(os.path.join(a.out, "detect", "summary.json")):
        print("exists", a.out)
        return
    os.makedirs(a.out, exist_ok=True)

    inputs = make_inputs(a.inputs, tau_win=int(round(a.tau / STEP_S)))
    raw = a.inputs.startswith("raw")
    sp = load_split(a.split)
    C = table(a.split, a.arm, "calpool", inputs)
    V = table(a.split, a.arm, "test", inputs)
    SC, SV = [], []
    if uses_date_folds(a.split):
        P = table(a.split, a.arm, "trainpool", inputs)
        if raw:
            P.x = [x for x, _ in standardise(P.items(), C, V)]
        for seed in a.seeds:
            sc, sv = date_fold_scores(P, C, V, seed, a.device, save=os.path.join(a.out, "nets"))
            SC.append(sc)
            SV.append(sv)
    else:
        item, flights = flight_pool(a.split, a.arm, inputs)
        if raw:
            item = dict(zip(flights, standardise([item[f] for f in flights], C, V)))
        for seed in a.seeds:
            sc, sv = flight_fold_scores(item, flights, C, V, seed, a.device, save=os.path.join(a.out, "nets"))
            SC.append(sc)
            SV.append(sv)
    sc, sv = np.mean(SC, 0), np.mean(SV, 0)
    np.savez(os.path.join(a.out, "scores.npz"), sc=sc, sv=sv)

    base = run_dir(a.split, "detectors", a.arm)
    S = evaluate_alarm(a.split, base, sp, C, V, sc, sv, a.out, alarm)
    print(
        f"{a.split} {a.inputs}: false alarms {S['far_all_neg_per_h']:.2f} / h, detected within 30 s "
        f"{S['delay_alarm_all']['detected_30s_frac']:.3f} -> {a.out}"
    )


if __name__ == "__main__":
    main()
