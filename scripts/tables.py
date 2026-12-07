"""Tables I-III of the paper from the outputs of evaluate.py.

Table I    training ablations at calibrated thresholds with paired tests against LOUPE on the same flights (exact
           McNemar test for detection; sign-flip test over flights for alarm counts, exact up to 18 flights, otherwise
           200k Monte Carlo draws); * = p < 0.05
Table II   all methods at calibrated thresholds: detection within 30 s / false alarms per hour; a rate is marked
           (\\miss) when the lower end of its flight-bootstrap 95 % interval exceeds one per hour; bold = highest
           detection among the unmarked methods; Mean = over the nine conditions (seven for EKF innovation, which
           the TU Delft logs lack), Within = the same with marked conditions counted as missed
Table III  detection at matched test false-alarm rate <= 1 per hour (oracle threshold)

Example:
    python scripts/tables.py --results results
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest

C9 = [
    "Real, new days",
    "Real, new maneuvers",
    "Real, reverse shift",
    "SIL, wind and load",
    "SIL, new maneuvers",
    "HIL, wind and load",
    "HIL, new maneuvers",
    "DragonFly",
    "HoverFly",
]
TABLE2 = [
    "LOUPE",
    "Physics residual",
    "Raw-signal head",
    "3-sigma residual",
    "LSTM-AE",
    "Isolation forest",
    "TranAD",
    "USAD",
    "EKF innovation",
    "Autocorrelation",
    "Imran et al.",
]
TABLE3 = [
    "LOUPE",
    "LOUPE, no command features",
    "Command and state head, no physics",
    "Raw-signal head",
    "Raw-signal head + command features",
    "Physics residual",
    "Full-input network",
    "No network",
    "Raw loss",
]
ABLATIONS = ["Raw loss", "No network", "Full-input network"]


def signflip(d, rng, n=200_000):
    d = np.asarray(d, float)
    d = d[d != 0]
    if not len(d):
        return 1.0
    obs = abs(d.sum())
    if len(d) <= 18:
        S = np.array(np.meshgrid(*[[-1, 1]] * len(d))).reshape(len(d), -1).T
    else:
        S = rng.choice([-1, 1], (n, len(d)))
    return float(np.mean(np.abs(S @ d) >= obs - 1e-9))


def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int(np.sum(~a & b)), int(np.sum(a & ~b))
    return 1.0 if n01 + n10 == 0 else binomtest(n01, n01 + n10, 0.5).pvalue


def fmt_fa(x):
    return f"{x:.2f}" if x < 10 else f"{x:.1f}" if x < 100 else f"{x:.0f}"


def fmt_det(x):
    return "100" if round(100 * x, 1) == 100 else f"{100 * x:.1f}"


def table1(cal, PF, rng):
    lines = ["TABLE I (calibrated; * paired p < 0.05 vs LOUPE)"]
    for c in [x for x in C9 if x != "Real, reverse shift"]:
        if ("LOUPE", c) not in cal:
            continue
        L = PF[(PF.method == "LOUPE") & (PF.condition == c)].set_index("fid")
        row = [c, f"{fmt_det(cal[('LOUPE', c)].det30)} / {fmt_fa(cal[('LOUPE', c)].fa)}"]
        for m in ABLATIONS:
            if (m, c) not in cal:
                row.append("--")
                continue
            Q = PF[(PF.method == m) & (PF.condition == c)].set_index("fid")
            ix = L.index.intersection(Q.index)
            A, B = L.loc[ix], Q.loc[ix]
            an = A.kind == "anom"
            p_det = mcnemar((A.delay[an] <= 30).fillna(False), (B.delay[an] <= 30).fillna(False))
            p_fa = signflip(B.alarms.to_numpy() - A.alarms.to_numpy(), rng)
            row.append(
                f"{fmt_det(cal[(m, c)].det30)}{'*' if p_det < 0.05 else ''} / {fmt_fa(cal[(m, c)].fa)}"
                f"{'*' if p_fa < 0.05 else ''}"
            )
        lines.append(" | ".join(row))
    return lines


def table2(cal):
    lines = ["TABLE II (calibrated; \\miss = flight-bootstrap lower end > 1/h)"]
    best = {
        c: max([cal[(m, c)].det30 for m in TABLE2 if (m, c) in cal and cal[(m, c)].fa_lo_flight <= 1.0] or [np.nan])
        for c in C9
    }
    for m in TABLE2:
        cells, dets, within = [], [], []
        for c in C9:
            if (m, c) not in cal:
                cells.append("--")
                continue
            v = cal[(m, c)]
            marked = v.fa_lo_flight > 1.0
            d = fmt_det(v.det30)
            if not marked and np.isclose(v.det30, best[c]):
                d = f"\\textbf{{{d}}}"
            cells.append(f"{d}/" + (f"\\miss{{{fmt_fa(v.fa)}}}" if marked else fmt_fa(v.fa)))
            dets.append(v.det30)
            within.append(0.0 if marked else v.det30)
        missing = {c for c in C9 if (m, c) not in cal}
        full = missing <= {"DragonFly", "HoverFly"}  # the TU Delft logs have no EKF innovations
        mean = f"{100 * np.mean(dets):.1f}" if full else "--"
        wm = f"{100 * np.mean(within):.1f}" if full else "--"
        lines.append(f"{m:<22} & " + " & ".join(cells) + f" & {mean} & {wm} \\\\")
    return lines


def table3(mat):
    M1 = mat[mat.fa_max == 1.0].pivot(index="condition", columns="method", values="det30")
    cols = [c for c in TABLE3 if c in M1.columns]
    lines = ["TABLE III (detection % at matched FA <= 1/h)", " " * 24 + " | ".join(cols)]
    for c in C9:
        if c in M1.index:
            lines.append(f"{c:<24}" + " ".join(f"{100 * M1.loc[c, m]:6.1f}" for m in cols))
    rows = [c for c in C9 if c in M1.index]
    lines.append(f"{'mean':<24}" + " ".join(f"{100 * M1.loc[rows, m].mean():6.1f}" for m in cols))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    CAL = pd.read_csv(os.path.join(a.results, "calibrated.csv"))
    cal = {(r.method, r.condition): r for r in CAL.itertuples()}
    PF = pd.read_csv(os.path.join(a.results, "perflight.csv"))
    MAT = pd.read_csv(os.path.join(a.results, "matched.csv"))
    lines = table1(cal, PF, np.random.default_rng(0)) + [""] + table2(cal) + [""] + table3(MAT)
    text = "\n".join(lines) + "\n"
    open(os.path.join(a.results, "tables.txt"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
