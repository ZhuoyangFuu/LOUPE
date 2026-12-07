"""Power channel: P_elec = c0 + c1 * sum_i T_i^(3/2) on healthy windows per airframe."""

from __future__ import annotations

import numpy as np


def power_feature(T):
    """sum_i T_i^(3/2) per sample; T (...,4) non-negative specific thrust."""
    T = np.maximum(np.asarray(T, float), 0.0)
    return (T**1.5).sum(-1)


def fit_power(P_elec, T):
    """Least squares fit of P = c0 + c1 * feature over samples. Returns (c0, c1, sigma_resid)."""
    x = power_feature(T)
    ok = np.isfinite(P_elec) & np.isfinite(x)
    A = np.column_stack([np.ones(ok.sum()), x[ok]])
    coef, *_ = np.linalg.lstsq(A, P_elec[ok], rcond=None)
    resid = P_elec[ok] - A @ coef
    return float(coef[0]), float(coef[1]), float(resid.std())


def power_residual(P_elec_win, T_win, c0, c1):
    """Per-window residual r_P = mean(P) - mean(prediction); inputs (W,L) and (W,L,4)."""
    pred = c0 + c1 * power_feature(T_win)
    return np.nanmean(P_elec_win, axis=1) - pred.mean(1)
