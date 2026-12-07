"""Imran et al. hybrid digital twin with calibrated control limits ("hybrid+consistency"), run with the authors' code
unchanged (Zenodo record 23422874, MIT licence) on the real RflyMAD flights.

Steps:
    1. convert   the real RflyMAD ULogs to their 20 Hz CSV format with their converter (--convert)
    2. match     their cases to our flight ids through the source ULog (case folder + file name)
    3. evaluate  with their grouped cross-validation, the groups set to our folds:
                   R0   three groups = the test flights of R0_f0, R0_f1, R0_f2 (every flight is a test flight once)
                   R2d  our test flights form one group, the training flights are grouped by day; only the fold whose
                        test group is our test set is kept
                 Their defaults: MEWMA lambda 0.1, run of 3, limits for 5 % of healthy 60 s stretches.
    4. write     runs/<split>/baselines/imran/detect/per_flight.csv in the format of the other baselines. Their output
                 is per flight (first alarm before the onset, detection delay), so alarms_pre is 0 or 1 and the false
                 alarm rate is a lower bound.

Example:
    python scripts/baseline_imran.py --code third_party/multicopter-fault-monitor --convert
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loupe.data import data_root, index, load_split, run_dir

KIND = {"test_anom": "anom", "test_healthy": "healthy", "test_other": "other"}
LISTS = ("fit", "cal", "val_healthy", "val_anom", "val_other", "test_healthy", "test_anom", "test_other")


def key(path):
    parts = [x for x in str(path).replace("\\", "/").split("/") if x]
    return (parts[-3] if len(parts) >= 3 else "", parts[-1])


def groups(name):
    roles, group = {}, {}
    if name == "R0":
        for k in range(3):
            sp = load_split(f"R0_f{k}")
            for l in ("test_healthy", "test_anom", "test_other"):
                for f in sp[l]:
                    roles[f], group[f] = l, f"R0_f{k}"
    else:
        sp = load_split(name)
        dates = index("rflymad")["date"]
        for l in LISTS:
            for f in sp.get(l, []):
                roles[f] = l
                group[f] = name if l.startswith("test") else f"day_{dates[f]}"
    return roles, group


def per_flight(res):
    d = res[res.role.isin(KIND)]
    fa = d.false_alarm_before_onset.astype(str).str.lower().eq("true")
    delay = pd.to_numeric(d.delay_s, errors="coerce")
    P = pd.DataFrame(
        {
            "flight_id": d.flight_id,
            "kind": d.role.map(KIND),
            "fault_type": d.fault_type,
            "status": d.status,
            "hours": d.duration_s.astype(float) / 3600,
            "t_inject": d.fault_onset_s.astype(float),
            "alarms_pre": fa.astype(int),
            "hours_pre": d.monitored_healthy_s.astype(float) / 3600,
            "delay_alarm": delay,
            "t_first_alarm": pd.to_numeric(d.fault_onset_s, errors="coerce") + delay,
        }
    )
    P.loc[P.kind != "anom", "delay_alarm"] = np.nan
    return P


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--code", required=True, help="folder of their multicopter-fault-monitor code")
    ap.add_argument("--csv", default=os.path.join(data_root(), "imran_csv"), help="their converted 20 Hz CSV files")
    ap.add_argument("--convert", action="store_true", help="convert the real RflyMAD ULogs first")
    ap.add_argument("--splits", nargs="+", default=["R0", "R2d"])
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    import twin_baseline as tb
    from rflymad import case_table, load_case

    if a.convert:
        import convert_ulog

        convert_ulog.convert(os.path.join(data_root(), "rflymad", "rflymad"), a.csv, domains=["Real"])
    ci = pd.read_csv(os.path.join(a.csv, "conversion_index.csv"), dtype={"case_id": str})
    ci["error"] = ci.error.fillna("").astype(str)
    ci = ci[(ci.domain == "Real") & (ci.error == "") & ci.case_id.ne("")]
    idx = index("rflymad")
    idx = idx[idx.subset == "Real"]
    ours = {key(p): f for f, p in zip(idx.index, idx.ulg_path)}
    ci["flight_id"] = [ours.get(key(s)) for s in ci.source]

    for name in a.splits:
        roles, group = groups(name)
        c = ci[ci.flight_id.isin(group)]
        gpath = os.path.join(a.csv, f"groups_{name}.csv")
        pd.DataFrame({"case_id": c.case_id, "group": c.flight_id.map(group)}).to_csv(gpath, index=False)
        tb.FOLD_GROUPS = gpath
        tb.N_FOLDS = len(set(group.values()))
        data = pd.concat([load_case(os.path.join(a.csv, f"Case_{k}.csv")) for k in c.case_id], ignore_index=True)
        data["case_id"] = data.case_id.astype(str)
        r, _ = tb.evaluate(data, "hybrid+consistency")
        r["case_id"] = r.case_id.astype(str)
        res = case_table(data).assign(case_id=lambda d: d.case_id.astype(str)).merge(r, on="case_id")
        res = res.merge(c[["case_id", "flight_id"]], on="case_id")
        res["role"] = res.flight_id.map(roles)
        res["group"] = res.flight_id.map(group)
        P = per_flight(res)
        for split in sorted({g for f, g in group.items() if roles[f].startswith("test")}):
            o = run_dir(split, "baselines", "imran", "detect")
            os.makedirs(o, exist_ok=True)
            Q = P[P.flight_id.map(group) == split]
            Q.to_csv(os.path.join(o, "per_flight.csv"), index=False)
            A = Q[Q.kind == "anom"]
            print(
                f"{split}: {len(Q)} flights, detected within 30 s {100 * (A.delay_alarm <= 30).mean():.1f} %, "
                f"false alarms >= {Q.alarms_pre.sum() / Q.hours_pre.sum():.2f} / h"
            )


if __name__ == "__main__":
    main()
