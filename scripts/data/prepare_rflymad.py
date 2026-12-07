"""Parse RflyMAD (real and SIL flights) or RflyMAD-HIL into the flight cache.

Steps:
    1. discover  every test case: folder metadata, TestInfo, fault commands, and the fault injection events logged in
                 the ULog (rfly_ctrl_lxl), which give the onset t_inject and the end t_end_inject in log time
    2. parse     each ULog to a uniform 100 Hz table (anti-aliased at 25 Hz), label 0 healthy / 1 fault / 2 after the
                 fault, t_rel = t - t_inject
    3. index     in-flight interval, healthy budget, airframe, unit and date per flight

RflyMAD-HIL needs two corrections. Some HIL test-case names repeat across folders, so a repeated id gets its folder as
suffix. And on HIL the logged injection message comes 1.6 s after the fault itself: the logged motor commands and body
rates move a median 1.55 s before it on every fault type (SIL +0.09 s, real -0.04 s). Onset and end move 1.6 s earlier
on every HIL flight; the logged values stay in rc_t_inject_log / rc_t_end_inject_log.

Input:  <LOUPE_DATA>/rflymad/{rflymad, rflymad-sil}   or   <LOUPE_DATA>/rflymad/rflymad-hil   (scripts/data/download_rflymad.sh)
Output: <LOUPE_CACHE>/rflymad (or hil)/{cases.csv, index.csv, flights/<flight_id>.parquet}

Example:
    python scripts/data/prepare_rflymad.py --dataset rflymad --workers 8
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from loupe.data import data_root, dataset_dir
from loupe.parse.rflyctrl import injection_events
from loupe.parse.testinfo import case_metadata, find_cases
from loupe.parse.ulog import check_flight, parse_ulog

ROOTS = {"rflymad": ["rflymad", "rflymad-sil"], "hil": ["rflymad-hil"]}
HIL_LABEL_SHIFT_S = 1.6
ANTIALIAS_HZ = 25.0


def discover_one(args):
    case_dir, root = args
    m = case_metadata(case_dir, root)
    m["root"] = root
    try:
        from pyulog import ULog
        if not m["ulg"]:
            m["err"] = "no ulg"
            return m
        u = ULog(m["ulg"][0], message_name_filter_list=["rfly_ctrl_lxl", "actuator_armed", "actuator_controls_0"])
        m["sys_uuid"] = u.msg_info_dict.get("sys_uuid")
        ev = injection_events(u)
        m.update({f"rc_{k}": v for k, v in ev.items() if k != "bursts"})
        m["err"] = ""
    except Exception as ex:  # noqa: BLE001
        m["err"] = repr(ex)[:120]
    return m


def discover(dataset, workers, limit=0):
    jobs = []
    for r in ROOTS[dataset]:
        root = os.path.join(data_root(), "rflymad", r)
        if not os.path.isdir(root):
            print("missing", root)
            continue
        jobs += [(c, root) for c in find_cases(root) if dataset == "hil" or not os.path.relpath(c, root).startswith("HIL-")]
    jobs = jobs[:limit] if limit else jobs
    print(f"{len(jobs)} cases", flush=True)
    with Pool(workers) as pool:
        df = pd.DataFrame(pool.map(discover_one, jobs, chunksize=4))
    df["flight_id"] = df.apply(lambda r: f"{r.subset}_{r.status}_{(r.fault_folder or 'na')}_{r.case}", axis=1)
    dup = df.flight_id.duplicated(keep=False)
    df.loc[dup, "flight_id"] = df.flight_id[dup] + "__" + df.status_folder[dup].astype(str)
    assert df.flight_id.is_unique
    df["fault_type"] = df.apply(lambda r: r.fault_type_id if r.fault_id else "no_fault", axis=1)
    df["ulg_path"] = df["ulg"].apply(lambda l: l[0] if l else None)
    return df.drop(columns=[c for c in ("control_sequence", "ulg") if c in df])


def wind_stats(case_dir):
    fp = os.path.join(case_dir, "wind_data.csv")
    if not os.path.exists(fp):
        return {"wind_mean": np.nan, "wind_max": np.nan}
    w = pd.read_csv(fp)
    return {"wind_mean": float(w["wind_speed"].mean()), "wind_max": float(w["wind_speed"].max())}


def labels(t, tin, tend):
    lab = np.zeros(len(t), np.int8)
    if tin is not None:
        lab[t >= tin] = 1
        if tend is not None:
            lab[t > tend] = 2
    return lab


def parse_one(args):
    r, out_dir, shift = args
    fid = r["flight_id"]
    try:
        df, meta = parse_ulog(r["ulg_path"], antialias_hz=ANTIALIAS_HZ)
        chk = check_flight(df, meta)
        fin = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v) - shift
        tin, tend = fin(r.get("rc_t_inject")), fin(r.get("rc_t_end_inject"))
        df["t_rel"] = (df["t"] - tin) if tin is not None else np.nan
        df["label"] = labels(df.t.to_numpy(), tin, tend)
        df.to_parquet(os.path.join(out_dir, f"{fid}.parquet"))
        inflight = df.inflight.to_numpy(bool)
        t = df.t.to_numpy()
        out = {"flight_id": fid, "ok": True, "parse_err": "", "n_rows": len(df), "hover_u": meta["hover_u_mean"],
               "has_esc_rpm": meta["has_esc_rpm"], "ctrl_source": meta["ctrl_source"], "duration_s": meta["duration_s"],
               **{f"chk_{k}": v for k, v in chk.items()}}
        if inflight.any():   # longest contiguous in-flight run
            e = np.diff(np.concatenate([[0], inflight.astype(int), [0]]))
            st, en = np.where(e == 1)[0], np.where(e == -1)[0]
            k = int(np.argmax(en - st))
            out.update(t_inflight_0=float(t[st[k]]), t_inflight_1=float(t[en[k] - 1]), n_inflight_runs=int(len(st)))
        if r.get("subset") == "Real":
            out.update(wind_stats(r["case_dir"]))
        return out
    except Exception as ex:  # noqa: BLE001
        return {"flight_id": fid, "ok": False, "parse_err": repr(ex)[:160]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="rflymad", choices=["rflymad", "hil"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N cases only (for a quick check)")
    a = ap.parse_args()
    t0 = time.time()
    D = dataset_dir(a.dataset)
    os.makedirs(os.path.join(D, "flights"), exist_ok=True)

    cases = discover(a.dataset, a.workers, a.limit)
    cases.to_csv(os.path.join(D, "cases.csv"), index=False)
    shift = HIL_LABEL_SHIFT_S if a.dataset == "hil" else 0.0
    with Pool(a.workers) as pool:
        res = pd.DataFrame(pool.map(parse_one, [(r, os.path.join(D, "flights"), shift) for r in cases.to_dict("records")], chunksize=2))
    idx = cases.merge(res, on="flight_id", how="left")

    if shift:
        idx["rc_t_inject_log"], idx["rc_t_end_inject_log"] = idx.rc_t_inject, idx.rc_t_end_inject
        idx["rc_t_inject"] = idx.rc_t_inject - shift
        idx["rc_t_end_inject"] = idx.rc_t_end_inject - shift
    real = idx.subset == "Real"
    idx["airframe_mm"] = np.where(real, 450, 0)        # every real flight is the 450 mm vehicle; 0 = simulated
    idx["unit"] = np.where(real, idx.sys_uuid.astype(str).str[-8:], "sim")
    idx["date"] = idx.ulg_path.str.extract(r"log_\d+_(\d{4}-\d+-\d+)-")[0]
    idx["healthy_inflight_s"] = np.where(idx.fault_type == "no_fault", idx.t_inflight_1 - idx.t_inflight_0,
                                         np.clip(np.minimum(idx.t_inflight_1, idx.rc_t_inject - 2.0) - idx.t_inflight_0, 0, None))
    idx["inject_in_flight"] = (idx.rc_t_inject > idx.t_inflight_0) & (idx.rc_t_inject < idx.t_inflight_1)
    idx.to_csv(os.path.join(D, "index.csv"), index=False)
    print(f"{len(idx)} flights, {int(idx.ok.fillna(False).sum())} parsed, {time.time() - t0:.0f} s")
    print(idx.groupby(["subset", "fault_type"]).size().to_string())


if __name__ == "__main__":
    main()
