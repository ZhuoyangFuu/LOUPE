"""Anti-aliased resampling in the ULog parser."""

import numpy as np
from scipy import signal

from loupe.parse.ulog import _resample, _interp_lin, _interp_zoh


def _tone_power(x, fs, f0, bw=0.5):
    f, P = signal.welch(x, fs, nperseg=len(x) // 4)
    m = np.abs(f - f0) <= bw
    return np.trapezoid(P[m], f[m])


def test_vibration_does_not_fold_into_band():
    rng = np.random.default_rng(0)
    t = np.cumsum(np.full(4000, 1 / 222.0) + rng.normal(0, 2e-5, 4000))  # jittered 222 Hz log
    y = np.sin(2 * np.pi * 1.0 * t) + 3 * np.sin(2 * np.pi * 95.0 * t)  # 1 Hz motion + 95 Hz vibration
    tg = np.arange(1.0, t[-1] - 1.0, 0.01)
    legacy = _resample(tg, t, y)  # point sampling: 95 Hz folds to 5 Hz
    aa = _resample(tg, t, y, antialias_hz=25)
    assert np.allclose(legacy, _interp_lin(tg, t, y))
    assert _tone_power(legacy, 100, 5.0) > 1.0
    assert _tone_power(aa, 100, 5.0) < 1e-3
    assert abs(_tone_power(aa, 100, 1.0) / _tone_power(np.sin(2 * np.pi * tg), 100, 1.0) - 1) < 0.02


def test_slow_topic_keeps_legacy_path():
    t = np.arange(0, 30, 0.05)  # 20 Hz (SIL actuator_controls_0)
    y = np.sin(t)
    tg = np.arange(0, 29, 0.01)
    assert np.array_equal(_resample(tg, t, y, antialias_hz=25, zoh=True), _interp_zoh(tg, t, y))
