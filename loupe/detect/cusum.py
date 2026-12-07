"""CUSUM on the combined evidence z_t = -log p_t.

C_t = max(0, C_{t-1} + z_t - drift). Under H0, z_t ~ Exp(1) (mean 1), so drift = 1 makes the increments zero-mean and
C_t a reflected random walk; a drift above 1 is the CUSUM allowance for a shift of -log p. An alarm is raised when
C_t > h; after an alarm the statistic resets and no new alarm is raised for ``holdoff_steps`` steps.
"""

from __future__ import annotations

import numpy as np

H_GRID = np.concatenate([np.linspace(0.5, 10, 39), np.linspace(10.5, 60, 100), np.linspace(62, 300, 120)])


def cusum(z, h, drift=1.0, holdoff_steps=10):
    """Returns (C (T,), alarms (T,) bool)."""
    z = np.asarray(z, float)
    T = len(z)
    C = np.zeros(T)
    alarms = np.zeros(T, bool)
    c = 0.0
    hold = 0
    for t in range(T):
        if hold > 0:
            hold -= 1
            c = 0.0
        else:
            c = max(0.0, c + z[t] - drift)
            if c > h:
                alarms[t] = True
                hold = holdoff_steps
                c = 0.0
        C[t] = c
    return C, alarms


def threshold_for_far(z_sequences, step_s, drift=1.0, target_far_per_hour=1.0, holdoff_steps=10):
    """Smallest h on H_GRID whose alarms per hour on healthy calibration sequences are at most the target.

    Returns (h, realized calibration rate at h). If no grid value meets the target, the largest is returned.
    """
    total_hours = sum(len(z) for z in z_sequences) * step_s / 3600.0
    n = np.array([sum(cusum(z, h, drift, holdoff_steps)[1].sum() for z in z_sequences) for h in H_GRID], float)
    rate = n / max(total_hours, 1e-9)
    ok = np.where(rate <= target_far_per_hour)[0]
    if not len(ok):
        return float(H_GRID[-1]), float("nan")
    return float(H_GRID[ok[0]]), float(rate[ok[0]])
