"""Download (optional), parse and split UAV-SEAD (Kabaoglu and Sariel, CC BY 4.0) for the independent real-flight check.

Labels come from the expert annotation in mapping.json (ranges in log microseconds). Class Normal = healthy. Class
Mechanical with an Actuator Outputs / Actuator Controls / Actuator Thrust range = actuator anomaly (fault_type motor,
the positive class); other Mechanical sub-labels (battery, magnetometer, vibration, raw acceleration) = fault_type
other. Onset = earliest range start, end = latest range end. The ULogs go through the RflyMAD parser (anti-alias
25 Hz, 100 Hz grid).

Inclusion rule: actuator_controls_0 and sensor_combined at >= 100 Hz, attitude at >= 10 Hz, at least 20 s in flight,
in-flight speed p99 <= 25 m/s (above that the velocity estimate has diverged), a four-arm vehicle (quad or coaxial X8),
onset inside the log. Logged PWM is blanked unless exactly four outputs are active.

Splits use the one vehicle with enough usable flights (coaxial X8, 25 h of Normal flights from Sep 2018 to Dec 2019).
Only Normal flights train or calibrate.
    SEADc        chronological: fit = Sep 2018, cal = Oct 2018, test = every date from 1 Nov 2018
    SEADr_f0-2   new days: dates shuffled (seed 0), fold k tests every third date from k, the other dates are split
                 2 : 1 into fit and calibration

Input:  <LOUPE_DATA>/sead/{mapping.json, ulg_files/}
Output: <LOUPE_CACHE>/sead/{index.csv, flights/}, splits/{SEADc, SEADr_f0, SEADr_f1, SEADr_f2}.json

Example:
    python scripts/data/prepare_sead.py --download --workers 8
"""
import argparse
import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd
from pyulog import ULog

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from loupe.data import data_root, dataset_dir, splits_dir
from loupe.parse.ulog import parse_ulog

URL = "https://huggingface.co/datasets/aykutkabaoglu/uav-flight-anomaly-dataset/resolve/main/"
VEHICLE_UUID = "003000443337510F37353832"
ACTUATOR = {"Actuator Outputs", "Actuator Controls", "Actuator Thrust"}
RAW = os.path.join(data_root(), "sead")


def fetch(rel):
    dst = os.path.join(RAW, rel)
    if os.path.exists(dst):
        return rel, "skip"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        with urllib.request.urlopen(URL + rel, timeout=120) as r, open(dst + ".part", "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
        os.replace(dst + ".part", dst)
        return rel, "ok"
    except Exception as ex:  # noqa: BLE001
        return rel, f"failed: {ex}"


def download(workers, classes=("Normal", "Mechanical")):
    fetch("mapping.json")
    m = json.load(open(os.path.join(RAW, "mapping.json")))
    keys = sorted(k for k, v in m.items() if any(a["class"] in classes for a in v["annotations"]))
    with ThreadPoolExecutor(workers) as ex:
        bad = [(k, s) for k, s in ex.map(fetch, [f"ulg_files/{k}.ulg" for k in keys]) if s.startswith("failed")]
    print(f"{len(keys)} logs, {len(bad)} failed")
    for k, s in bad:
        print(k, s)


def topic_rate(u, name):
    d = next((x for x in u.data_list if x.name == name), None)
    if d is None:
        return 0.0
    ts = d.data["timestamp"]
    return float((len(ts) - 1) / max((ts[-1] - ts[0]) / 1e6, 1e-6))


def parse_one(k_ann):
    k, ann = k_ann
    fid = "Real_SEAD_" + k.replace("/", "_")
    path = os.path.join(RAW, "ulg_files", k + ".ulg")
    r = {"flight_id": fid, "key": k, "subset": "Real", "airframe_mm": 450, "status": "sead", "ok": False, "fault_mode": "natural",
         "eff": "", "rc_ctrl_min": "", "fault_id": np.nan, "fault_type": "no_fault", "rc_t_inject": np.nan, "rc_t_end_inject": np.nan}
    try:
        u = ULog(path)
        sc = next(x for x in u.data_list if x.name == "sensor_combined")
        t0 = float(sc.data["timestamp"][0])
        ao = next((x for x in u.data_list if x.name == "actuator_outputs" and x.multi_id == 0), None)
        active = -1
        if ao is not None:
            active = sum(1 for i in range(8) if f"output[{i}]" in ao.data and np.nanmax(ao.data[f"output[{i}]"]) > 1100
                         and np.nanstd(ao.data[f"output[{i}]"]) > 5)
        r.update(uuid=str(u.msg_info_dict.get("sys_uuid", "?")), autostart=u.initial_parameters.get("SYS_AUTOSTART"),
                 rate_sc=topic_rate(u, "sensor_combined"), rate_ac0=topic_rate(u, "actuator_controls_0"),
                 rate_att=topic_rate(u, "vehicle_attitude"), n_active_outputs=active)
        r["date"] = next((c for c in k.split("/") if re.fullmatch(r"\d{4}-\d{2}-\d{2}", c)), "unknown")
        classes = [a["class"] for a in ann]
        r["sead_class"] = "+".join(classes)
        sub, ranges = [], []
        for a in ann:
            if a["class"] != "Mechanical":
                continue
            for name, rr in a["ranges"]:
                sub.append(name)
                ranges += [((x[0] - t0) / 1e6, (x[1] - t0) / 1e6, name) for x in rr]
        df, _ = parse_ulog(path, antialias_hz=25.0)
        if active != 4:
            for i in range(4):
                df[f"u_pwm_{i}"] = np.nan
        tin = tend = None
        if "Mechanical" in classes:
            act = [x for x in ranges if x[2] in ACTUATOR]
            use = act or ranges
            r["fault_type"] = "motor" if act else "other"
            r["sublabels"] = "|".join(sorted(set(sub)))
            if use:
                tin, tend = min(x[0] for x in use), max(x[1] for x in use)
                r["rc_t_inject"], r["rc_t_end_inject"] = tin, tend
        elif classes != ["Normal"]:
            r["fault_type"] = "other"
        df["t_rel"] = (df.t - tin) if tin is not None else np.nan
        lab = np.zeros(len(df), np.int8)
        if tin is not None:
            lab[df.t >= tin] = 1
            lab[df.t > tend] = 2
        df["label"] = lab
        df.to_parquet(os.path.join(dataset_dir("sead"), "flights", fid + ".parquet"))
        m = df.inflight.to_numpy()
        speed = np.linalg.norm(df[["vb_x", "vb_y", "vb_z"]].to_numpy(float), axis=1)
        r.update(ok=True, duration_s=float(df.t.iloc[-1]), inflight_s=float(m.sum() / 100),
                 speed_p99=float(np.nanquantile(speed[m], 0.99)) if m.any() else np.nan,
                 healthy_inflight_s=float(((df.label == 0) & (df.t_rel.fillna(-1e9) < -2) & df.inflight).sum() / 100),
                 tin_inside=bool(tin is None or 0 <= tin <= df.t.iloc[-1]))
        r["include"] = bool(r["rate_ac0"] >= 100 and r["rate_sc"] >= 100 and r["rate_att"] >= 10 and r["inflight_s"] >= 20
                            and r["speed_p99"] <= 25 and r["n_active_outputs"] in (4, 8) and r["tin_inside"])
    except Exception as ex:  # noqa: BLE001
        r["err"] = repr(ex)[:160]
    return r


def make_splits(I, out_dir):
    V = I[(I.uuid == VEHICLE_UUID) & (I.include == True) & (I.date != "unknown")]  # noqa: E712
    normal = V.sead_class.isin(["Normal", "Normal+Normal"])
    pos = V.fault_type == "motor"
    other = V.sead_class.str.contains("Mechanical", na=False) & ~pos
    ids = lambda m: sorted(V[m].flight_id.tolist())
    os.makedirs(out_dir, exist_ok=True)

    def write(name, fit_d, cal_d, test_d):
        assert not (set(fit_d) & set(cal_d) or set(fit_d) & set(test_d) or set(cal_d) & set(test_d))
        d = V.date
        sp = {"name": name, "fit": ids(normal & d.isin(fit_d)), "cal": ids(normal & d.isin(cal_d)),
              "val_healthy": [], "val_anom": [], "val_other": [], "test_healthy": ids(normal & d.isin(test_d)),
              "test_anom": ids(pos & d.isin(test_d)), "test_other": ids(other & d.isin(test_d))}
        hours = V.set_index("flight_id").inflight_s
        h = lambda l: round(float(hours.loc[l].sum()) / 3600, 2)
        sp["summary"] = {**{k: len(v) for k, v in sp.items() if isinstance(v, list)}, "fit_h": h(sp["fit"]), "cal_h": h(sp["cal"]),
                         "test_healthy_h": h(sp["test_healthy"]), "n_dates": [len(fit_d), len(cal_d), len(test_d)]}
        json.dump(sp, open(os.path.join(out_dir, name + ".json"), "w"), indent=1)
        print(name, sp["summary"])

    dates = sorted(V.date.unique())
    write("SEADc", [x for x in dates if x.startswith("2018-09")], [x for x in dates if x.startswith("2018-10")],
          [x for x in dates if x >= "2018-11-01"])
    P = np.array(dates)
    np.random.default_rng(0).shuffle(P)
    for k in range(3):
        test = list(P[k::3])
        rest = [x for x in P if x not in set(test)]
        n = int(round(len(rest) * 2 / 3))
        write(f"SEADr_f{k}", rest[:n], rest[n:], test)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--download", action="store_true", help="fetch mapping.json and the Normal / Mechanical logs first")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--splits-out", default=None, help="default: the repository's splits/ folder")
    a = ap.parse_args()
    if a.download:
        download(a.workers)
    os.makedirs(os.path.join(dataset_dir("sead"), "flights"), exist_ok=True)
    m = json.load(open(os.path.join(RAW, "mapping.json")))
    rows = [(k, v["annotations"]) for k, v in m.items() if os.path.exists(os.path.join(RAW, "ulg_files", k + ".ulg"))]
    with Pool(a.workers) as pool:
        I = pd.DataFrame(pool.map(parse_one, rows, chunksize=4))
    I.to_csv(os.path.join(dataset_dir("sead"), "index.csv"), index=False)
    print(len(I), "flights, parsed", int(I.ok.sum()), "included", int(I.get("include", pd.Series(dtype=bool)).fillna(False).sum()))
    make_splits(I, a.splits_out or splits_dir())


if __name__ == "__main__":
    main()
