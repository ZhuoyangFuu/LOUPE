"""Methods and test conditions of the paper, and how a trained method's window scores are read back.

A LOUPE-type method is a trained head (runs/<split>/heads/<head>/scores.npz) on top of a detector arm
(runs/<split>/detectors/<arm>); its alarm channel is the head p-value alone, the head p-value Fisher-combined with the
rotor-channel p-value, or the raw head logit. Every split of a condition has its own threshold, calibrated on that
split's calibration pool for at most one alarm per hour.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

from ..data import run_dir, splits_dir
from ..detect.conformal import ConformalChannel, fisher_combine
from .protocol import GRID, calibrated_index, calibration_counts, flight_records

HEAD_DRIFT = 3.0
DETECTOR_DRIFT = 1.5

# method -> (head directory, detector arm, alarm channel)
#   fisher = head p-value combined with the rotor-channel p-value; head = head p-value alone; logit = raw head logit
METHODS = {
    "LOUPE": ("loupe", "loupe", "fisher"),
    "LOUPE, head channel only": ("loupe", "loupe", "head"),
    "LOUPE, no conformal step": ("loupe", "loupe", "logit"),
    "LOUPE, no command features": ("nocmd", "loupe", "fisher"),
    "LOUPE, command baseline 10 s": ("loupe_tau10", "loupe", "fisher"),
    "LOUPE, command baseline 40 s": ("loupe_tau40", "loupe", "fisher"),
    "No network": ("nonet", "nonet", "fisher"),
    "Raw loss": ("rawloss", "rawloss", "fisher"),
    "Full-input network": ("fullinput", "fullinput", "fisher"),
    "Command and state head, no physics": ("cmdstate", "loupe", "head"),
    "Raw-signal head": ("raw", "loupe", "head"),
    "Raw-signal head + command features": ("rawcmd", "loupe", "head"),
}
BOOT_METHODS = ("LOUPE", "Raw-signal head")
# baselines evaluated from their per-flight tables (scripts/baselines.py and scripts/baseline_imran.py)
BASELINES = {
    "3-sigma residual": "sigma3",
    "LSTM-AE": "lstm_ae",
    "Isolation forest": "iforest",
    "TranAD": "tranad",
    "USAD": "usad",
    "EKF innovation": "ekf",
    "Autocorrelation": "autocorr",
    "Imran et al.": "imran",
}


def conditions():
    td = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(splits_dir(), "TD_*.json")))
    return {
        "Real, new days": ["R0_f0", "R0_f1", "R0_f2"],
        "Real, new maneuvers": ["R2d"],
        "Real, reverse shift": ["R4"],
        "SIL, wind and load": ["S4"],
        "SIL, new maneuvers": ["S2s"],
        "HIL, wind and load": ["H4"],
        "HIL, new maneuvers": ["H2s"],
        "DragonFly": [s for s in td if "DragonFly" in s],
        "HoverFly": [s for s in td if "HoverFly" in s],
        "UAV-SEAD, chronological": ["SEADc"],
        "UAV-SEAD, new days": ["SEADr_f0", "SEADr_f1", "SEADr_f2"],
    }


def head_channels(split, head, arm, channel):
    """Calibration-pool z sequences, test window table and test z of a trained head."""
    Z = np.load(run_dir(split, "heads", head, "scores.npz"))
    sc, sv = Z["sc"], Z["sv"]
    C = pd.read_parquet(run_dir(split, "features", f"{arm}_calpool.parquet"))
    W = pd.read_parquet(run_dir(split, "detectors", arm, "detect", "windows.parquet"))
    assert len(C) == len(sc) and len(W) == len(sv), split
    if channel == "logit":
        zc, zv = sc, sv
    else:
        cc = ConformalChannel(sc)
        pc, pv = cc.p_value(sc), cc.p_value(sv)
        if channel == "fisher":
            pc = fisher_combine([pc, C.p_anom.to_numpy()])[1]
            pv = fisher_combine([pv, W.p_anom.to_numpy()])[1]
        zc, zv = -np.log(np.clip(pc, 1e-300, 1)), -np.log(np.clip(pv, 1e-300, 1))
    groups = [ix for _, ix in C.groupby("flight_id", sort=False).indices.items()]
    return [zc[g] for g in groups], W, zv


def split_records(method, split):
    """(per-flight records, fold info) of one method on one split, or None when its runs are missing."""
    td = split.startswith("TD_")
    if method == "Physics residual":
        d = run_dir(split, "detectors", "physres")
        if not os.path.exists(os.path.join(d, "detect", "windows.parquet")):
            return None
        W = pd.read_parquet(os.path.join(d, "detect", "windows.parquet"))
        h = json.load(open(os.path.join(d, "detector.json")))["h"]
        k = int(np.argmin(np.abs(GRID - h)))
        return flight_records(W, W.z.to_numpy(), DETECTOR_DRIFT, td), dict(h=h, hcal=k)
    head, arm, channel = METHODS[method]
    if not os.path.exists(run_dir(split, "heads", head, "scores.npz")):
        return None
    zc, W, zv = head_channels(split, head, arm, channel)
    cnt, hrs = calibration_counts(zc, HEAD_DRIFT)
    k = calibrated_index(cnt, hrs)
    return flight_records(W, zv, HEAD_DRIFT, td), dict(h=GRID[k], hcal=k, cnt=cnt, hrs=hrs)
