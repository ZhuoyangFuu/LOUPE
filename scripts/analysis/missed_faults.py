"""Faults LOUPE misses within 30 s on RflyMAD real, new days (R0_f0-f2), by fault mode, label size and number of
faulty rotors, plus the isolation at the first alarm; and TU Delft detection by tip loss. Reads per-flight tables only.

Example:
    python scripts/analysis/missed_faults.py
"""

import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from loupe.data import index, run_dir, runs_root


def per_flight(splits):
    return pd.concat(
        [pd.read_csv(run_dir(s, "heads", "loupe", "detect", "per_flight.csv")) for s in splits], ignore_index=True
    )


def main():
    P = per_flight(["R0_f0", "R0_f1", "R0_f2"])
    A = P[P.kind == "anom"].copy()
    A["d30"] = (A.delay_alarm <= 30).fillna(False)
    M = A[~A.d30]
    print(
        f"fault flights {len(A)}, detected within 30 s {int(A.d30.sum())}, missed {len(M)} "
        f"(alarm later {int((M.delay_alarm > 30).sum())}, never {int(M.delay_alarm.isna().sum())})"
    )
    print("by fault mode (detected / total):", {m: f"{int(g.d30.sum())}/{len(g)}" for m, g in A.groupby("fault_mode")})
    small = A.eff >= 0.9
    print(
        f"labels <= 0.85: {int(A[~small].d30.sum())}/{int((~small).sum())}; "
        f"labels 0.90-0.95: {int(A[small].d30.sum())}/{int(small.sum())}"
    )
    print(
        f"single rotor missed {int((M.n_motors_faulty == 1).sum())}/{int((A.n_motors_faulty == 1).sum())}; "
        f"two or more missed {int((M.n_motors_faulty > 1).sum())}/{int((A.n_motors_faulty > 1).sum())}"
    )
    D = A[A.d30]
    s1, mm = D[D.n_motors_faulty == 1], D[D.n_motors_faulty > 1]
    print(
        f"isolation at the first alarm: single rotor named {int(s1.iso_exact.sum())}/{len(s1)}; "
        f"multi-rotor exact set {100 * mm.iso_exact.mean():.0f} %"
    )

    idx = index("tudelft")
    for v in ("DragonFly", "HoverFly"):
        splits = sorted(
            os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(runs_root(), f"TD_{v}_*", "heads"))
        )
        T = per_flight(splits)
        TA = T[T.kind == "anom"].copy()
        TA["d30"] = (TA.delay_alarm <= 30).fillna(False)
        TA["sev"] = idx.loc[TA.flight_id, "sev"].to_numpy()
        H = T[T.kind == "healthy"]
        print(
            v,
            "detected by tip loss [%] (-1 = loose propeller):",
            {int(k): f"{int(g.d30.sum())}/{len(g)}" for k, g in TA.groupby("sev")},
            f"| healthy flights: {int(H.alarms_pre.sum())} alarms in {H.hours_pre.sum():.2f} h",
        )


if __name__ == "__main__":
    main()
