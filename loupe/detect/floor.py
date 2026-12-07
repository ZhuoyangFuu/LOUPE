"""Rotor-score floor.

The rotor score s = ||delta||_1 of a healthy window is either exactly 0 or floating-point round-off (<= 2e-13 on every
detector of the paper), while every genuine score is >= 6e-8. The conformal p-value ranks s against the calibration
scores, so without a floor the round-off would decide the rotor p-value of 5-23 % of healthy windows (p ~ 0.01-0.2
instead of 1), differently on x86 and ARM builds. FLOOR sets s < 1e-9 to 0 before ranking, in calibration and test.

Stored p-values can be floored exactly without recomputing s: with n calibration scores of which n_g are genuine
(>= FLOOR), a window with round-off s had p >= (1 + n_g) / (n + 1) = tau and a genuine window p <= tau; after the floor
the round-off windows get p = 1 and genuine windows keep their p (their rank among the genuine calibration scores is
unchanged). Windows with p == tau exactly are ambiguous (a few per split); when s is known it decides, otherwise they
are kept (treated as genuine).
"""

import json, os
import numpy as np

FLOOR = 1e-9


def floor_scores(s):
    s = np.asarray(s, float).copy()
    s[s < FLOOR] = 0.0
    return s


def tau_of(cal_anom):
    a = np.asarray(cal_anom, float)
    return (1.0 + np.sum(a >= FLOOR)) / (len(a) + 1.0), len(a)


def floor_p(p, cal_anom, s=None):
    """Floored conformal p-values of the rotor channel from stored ones (exact; see module doc)."""
    p = np.asarray(p, float)
    tau, n = tau_of(cal_anom)
    k = p * (n + 1) - 1
    assert np.all(np.abs(k - np.round(k)) < 1e-6), "p-values are not on the lattice of this calibration set"
    if s is not None:
        return np.where(np.asarray(s, float) < FLOOR, 1.0, p)
    return np.where(
        p >= tau * (1 - 1e-12), 1.0, p
    )  # p == tau: round-off above every calibration round-off value (far more common than a genuine score below every genuine one)


def cal_of(detector_dir):
    """Calibration rotor scores of a stored detector."""
    return np.asarray(json.load(open(os.path.join(detector_dir, "detector.json")))["cal_scores"]["anom"], float)
