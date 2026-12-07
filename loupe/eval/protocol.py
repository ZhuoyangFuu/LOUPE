"""Evaluation protocol of the paper: CUSUM alarms on a grid of thresholds, per-flight outcomes, condition metrics.

Metrics of a condition (one or more splits):
    det30  fraction of fault flights with a first alarm within 30 s of the onset
    fa     false alarms per hour over every window before the onset (healthy flights and the healthy part of fault
           flights; TU Delft: healthy flights only, since its damage is present from takeoff)
    t50    median detection delay (inf when fewer than half are detected)
The calibrated threshold of a split is the smallest grid value with at most one false alarm per hour on the split's
calibration pool; the operating curves use one threshold for all splits of a condition.
"""

from __future__ import annotations

import numpy as np

from ..data import info
from ..detect.cusum import H_GRID

STEP_S = 0.5
HOLD = 10
GRID0 = np.asarray(H_GRID)  # thresholds the calibration may select
GRID = np.unique(np.concatenate([GRID0, np.linspace(310, 2000, 170)]))  # wider grid for the operating curves


def cusum_grid(z, H, drift, hold=HOLD):
    """Alarms (T, len(H)) of the CUSUM of loupe.detect.cusum for every threshold in H at once."""
    G = len(H)
    c = np.zeros(G)
    hc = np.zeros(G, int)
    A = np.zeros((len(z), G), bool)
    for t, zt in enumerate(z):
        act = hc == 0
        hc[~act] -= 1
        c = np.where(act, np.maximum(0.0, c + zt - drift), 0.0)
        al = act & (c > H)
        c[al] = 0.0
        hc[al] = hold
        A[t] = al
    return A


def flight_records(W, z, drift, healthy_only_fa=False, hold=HOLD):
    """Per test flight and threshold: alarms before the onset, hours before the onset, delay of the first alarm after
    the onset. W = test window table (flight_id, kind, t_end), z = CUSUM score per window."""
    out = []
    for fid, ix in W.groupby("flight_id", sort=False).indices.items():
        g = W.iloc[ix]
        kind = g.kind.iloc[0]
        r = info(fid)
        A = cusum_grid(z[ix], GRID, drift, hold)
        te = g.t_end.to_numpy()
        tin = r.rc_t_inject if kind != "healthy" and np.isfinite(r.rc_t_inject) else np.nan
        tend = r.rc_t_end_inject if kind != "healthy" and np.isfinite(r.rc_t_end_inject) else np.nan
        pre = te < tin if np.isfinite(tin) else np.ones(len(te), bool)
        use = (kind == "healthy") if healthy_only_fa else True
        rec = dict(
            fid=fid,
            kind=kind,
            al=A[pre].sum(0) * use,
            hrs=pre.sum() * STEP_S / 3600 * use,
            delay=np.full(len(GRID), np.nan),
        )
        if np.isfinite(tin):
            post = (te >= tin) & (te <= (tend if np.isfinite(tend) else 1e9))
            P = A[post]
            hit = P.any(0)
            rec["delay"][hit] = te[post][P[:, hit].argmax(0)] - tin
        out.append(rec)
    return out


def calibration_counts(zseqs, drift, hold=HOLD):
    """Alarm counts (n flights, len(GRID)) and hours per calibration flight."""
    return (
        np.array([cusum_grid(z, GRID, drift, hold).sum(0) for z in zseqs]),
        np.array([len(z) * STEP_S / 3600 for z in zseqs]),
    )


def calibrated_index(cnt, hrs, target=1.0):
    """Grid index of the calibrated threshold: smallest h in GRID0 with at most `target` alarms per hour."""
    rate = cnt.sum(0) / max(hrs.sum(), 1e-9)
    ok = np.where((rate <= target) & np.isin(GRID, GRID0))[0]
    return int(ok[0]) if len(ok) else int(np.where(GRID == GRID0[-1])[0][0])


def aggregate(recs, hsel):
    """Condition metrics; hsel = grid index per fold ({fold: index}) or one index for all."""
    A = [r for r in recs if r["kind"] == "anom"]
    hs = (lambda r: hsel[r["_fold"]]) if isinstance(hsel, dict) else (lambda r: hsel)
    al = sum(r["al"][hs(r)] for r in recs)
    hrs = sum(r["hrs"] for r in recs)
    d = np.array([r["delay"][hs(r)] for r in A])
    det = float(np.mean(np.nan_to_num(d, nan=1e9) <= 30)) if len(A) else np.nan
    t50 = float(np.median(np.nan_to_num(d, nan=1e9))) if len(A) else np.nan
    return dict(
        det30=det, alarms=int(al), hours=hrs, fa=al / hrs if hrs else np.nan, t50=t50 if t50 < 1e8 else np.inf, n=len(A)
    )


def cluster_ci(recs, hsel, by="flight", B=2000, rng=None):
    """95 % percentile interval of the false-alarm rate with flights (or dates = folds) resampled with replacement."""
    rng = rng or np.random.default_rng(0)
    hs = (lambda r: hsel[r["_fold"]]) if isinstance(hsel, dict) else (lambda r: hsel)
    al = np.array([r["al"][hs(r)] for r in recs], float)
    hr = np.array([r["hrs"] for r in recs], float)
    keep = hr > 0
    al, hr = al[keep], hr[keep]
    if not len(hr):
        return np.nan, np.nan
    if by == "date":  # TU Delft: one fold = one left-out date
        g = np.array([r["_fold"] for r, k in zip(recs, keep) if k])
        u = np.unique(g)
        al, hr = np.array([al[g == x].sum() for x in u]), np.array([hr[g == x].sum() for x in u])
    i = rng.integers(0, len(hr), (B, len(hr)))
    rate = al[i].sum(1) / np.maximum(hr[i].sum(1), 1e-12)
    return float(np.quantile(rate, 0.025)), float(np.quantile(rate, 0.975))
