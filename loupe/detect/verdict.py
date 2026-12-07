"""Verdict of each window.

anomaly  : alarm and p_anom < 0.01 (a rotor explains the residual; report lambda_hat, motor_idx)
sensor   : alarm and (max EKF test ratio > 1 or (p_res < 0.01 and p_anom > 0.05))
nuisance : no alarm and p_nuis < 0.01 (report s, w, c)
nominal  : otherwise
"""

from __future__ import annotations

import numpy as np


def verdict(alarm, p_anom, p_res, p_nuis=None, ekf_ratio=None, thr=None):
    thr = thr or {"p_anom": 0.01, "p_res": 0.01, "p_nuis": 0.01, "ekf_ratio": 1.0}
    alarm = np.asarray(alarm, bool)
    p_anom = np.asarray(p_anom, float)
    p_res = np.asarray(p_res, float)
    n = len(alarm)
    p_nuis = np.ones(n) if p_nuis is None else np.asarray(p_nuis, float)
    ekf = np.zeros(n) if ekf_ratio is None else np.nan_to_num(np.asarray(ekf_ratio, float))
    out = np.full(n, "nominal", dtype=object)
    anomaly = alarm & (p_anom < thr["p_anom"])
    sensor = alarm & ~anomaly & ((ekf > thr["ekf_ratio"]) | ((p_res < thr["p_res"]) & (p_anom > 0.05)))
    nuisance = ~alarm & (p_nuis < thr["p_nuis"])
    out[nuisance] = "nuisance"
    out[sensor] = "sensor"
    out[anomaly] = "anomaly"
    # alarms that fit neither rule are kept as 'alarm_unclassified' so that nothing is silently dropped
    out[alarm & ~anomaly & ~sensor] = "alarm_unclassified"
    return out
