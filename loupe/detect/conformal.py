"""Conformal p-values and their combination."""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2


class ConformalChannel:
    """p(c) = (1 + #{cal >= c}) / (1 + N_cal). A larger score is more anomalous."""

    def __init__(self, cal_scores):
        self.cal = np.sort(np.asarray(cal_scores, float))
        self.n = len(self.cal)

    def p_value(self, scores):
        s = np.asarray(scores, float)
        n_ge = self.n - np.searchsorted(self.cal, s, side="left")
        return (1.0 + n_ge) / (1.0 + self.n)


def fisher_combine(p_list):
    """S = -2 sum log p_k ~ chi2(2K) under H0; returns (S, p_comb)."""
    P = np.stack([np.asarray(p, float) for p in p_list], 0)
    S = -2.0 * np.log(np.clip(P, 1e-300, 1.0)).sum(0)
    return S, chi2.sf(S, df=2 * P.shape[0])


def weighted_exp_combine(p_main, p_aux, w):
    """Combine two p-values with the auxiliary channel down-weighted by w in (0, 1].

    X = -log p_main and Y = -log p_aux are Exp(1) under H0; T = X + w Y has
    P(T > t) = (e^-t - w e^(-t / w)) / (1 - w) for w < 1 and (1 + t) e^-t for w = 1 (the Fisher combination).
    Returns (z, p) with z = -log P(T > t) ~ Exp(1) under H0.
    """
    X = -np.log(np.clip(np.asarray(p_main, float), 1e-300, 1.0))
    Y = -np.log(np.clip(np.asarray(p_aux, float), 1e-300, 1.0))
    t = X + w * Y
    if abs(w - 1.0) < 1e-9:
        z = t - np.log1p(t)
    else:
        # -log[(e^-t - w e^(-t/w)) / (1 - w)] = t - log[(1 - w e^(-t (1/w - 1))) / (1 - w)], stable for t >= 0
        z = t - np.log((1.0 - w * np.exp(-t * (1.0 / w - 1.0))) / (1.0 - w))
    z = np.maximum(z, 0.0)
    return z, np.exp(-z)
