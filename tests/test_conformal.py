import numpy as np
from scipy.stats import kstest
from loupe.detect.conformal import ConformalChannel, fisher_combine
from loupe.detect.cusum import cusum, threshold_for_far


def test_pvalues_uniform_on_gaussian():
    rng = np.random.default_rng(0)
    # N_cal >> N_test: conditional on one calibration set the p-values are only approximately
    # uniform (shared empirical-CDF error ~ 1/sqrt(N_cal)), so keep that error below KS resolution.
    cal = rng.normal(size=100000)
    ch = ConformalChannel(cal)
    p = ch.p_value(rng.normal(size=2000))
    assert kstest(p, "uniform").pvalue > 0.05
    assert p.min() >= 1 / 100001 and p.max() <= 1.0


def test_fisher_uniform_under_null():
    rng = np.random.default_rng(1)
    chans = [ConformalChannel(rng.normal(size=100000)) for _ in range(3)]
    ps = [c.p_value(rng.normal(size=2000)) for c in chans]
    S, pc = fisher_combine(ps)
    assert kstest(pc, "uniform").pvalue > 0.05


def test_cusum_alarms_on_shift_and_threshold_far():
    rng = np.random.default_rng(2)
    # healthy: -log U ~ Exp(1)
    seqs = [-np.log(rng.uniform(size=3600)) for _ in range(5)]  # 5 x 1 h at 1 s step
    h, far = threshold_for_far(seqs, step_s=1.0, drift=1.5, target_far_per_hour=1.0, holdoff_steps=5)
    assert far <= 1.0 and 2 < h < 60, (h, far)
    z = -np.log(rng.uniform(size=600))
    z[300:] += 2.0  # shift at 300
    C, al = cusum(z, h, drift=1.5, holdoff_steps=5)
    assert al[300:].any() and not al[:250].any()
