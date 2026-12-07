"""RflyMAD per-case metadata: folder layout, TestInfo (xlsx for real, csv for SIL/HIL), fault parameters.

Kaggle layout:
  Real:    Real-<Motor|No_Fault|Sensors>/<status>[-<sensor>]/<n>_<k>/{TestInfo_<date>.xlsx, log_*/..ulg, rfly_real_*/, wind_data.csv|no_wind_data.txt}
  SIL/HIL: <SIL|HIL>-<Fault>/[<SIL|HIL>-<Fault>/]<status>-<fault>/TestCase_<n>_<caseid>/{TestInfo.csv, Log/*.ulg, TLog/, TrueData/}

Fault IDs (from the data, folder names as ground truth): 123450 motor, 123452 accelerometer, 123453 gyroscope,
123454 barometer, 123455 magnetometer, 123456 GPS; 12354x = environment faults in simulation (123545 wind).
Motor fault parameter modes (params after the fault id in the control sequence):
  [1, e0, e1, e2, e3]                      step: efficiencies, persistent until the end command
  [2, (s0,e0,T0), (s1,e1,T1), ...]         ramp: efficiency from s to e over T seconds, then persistent
  [11, period, duration, e0, e1, e2, e3]   pulses: efficiencies applied for `duration` s every `period` s
"""

from __future__ import annotations

import glob, os, re
import numpy as np
import pandas as pd

# Fault-id families observed in the data (folder names agree except for 7 real cases):
FAULT_ID_NAME = {
    123450: "motor",
    123451: "propeller",
    123452: "accelerometer",
    123453: "gyroscope",
    123454: "barometer",
    123455: "magnetometer",
    123456: "GPS",
    123457: "load_lose",
    123458: "load_lose",
    123459: "load_lose",
    123540: "low_voltage",
    123541: "low_voltage",
    123542: "low_voltage",
    123543: "low_voltage",
    123544: "wind_affect",
    123545: "wind_affect",
    123546: "wind_affect",
    123547: "wind_affect",
    123548: "wind_affect",
    123549: "wind_affect",
}
FOLDER_FAULT = {
    "motor": "motor",
    "no_fault": "no_fault",
    "sensors": None,
    "wind": "wind_affect",
    "load": "load_lose",
    "prop": "propeller",
    "propeller": "propeller",
    "voltage": "low_voltage",
    "low_voltage": "low_voltage",
    "nofault": "no_fault",
    "acce": "accelerometer",
    "acc": "accelerometer",
    "accelerometer": "accelerometer",
    "gyro": "gyroscope",
    "gyroscope": "gyroscope",
    "baro": "barometer",
    "barometer": "barometer",
    "mag": "magnetometer",
    "magnetometer": "magnetometer",
    "gps": "GPS",
}
STATUS = ["hover", "waypoint", "velocity", "circling", "acce", "dece"]


def find_cases(root: str) -> list[str]:
    """Case directories = directories containing a TestInfo file."""
    out = set()
    for f in glob.glob(os.path.join(root, "**", "TestInfo*.xlsx"), recursive=True) + glob.glob(
        os.path.join(root, "**", "TestInfo.csv"), recursive=True
    ):
        out.add(os.path.dirname(f))
    return sorted(out)


def folder_meta(case_dir: str, root: str) -> dict:
    rel = os.path.relpath(case_dir, root).split(os.sep)
    top = rel[0]  # e.g. Real-Motor, SIL-Wind, SIL_Motor_1, HIL-Wind
    tt = re.split(r"[-_]", top)
    subset = tt[0]  # Real / SIL / HIL
    top_fault = "_".join(tt[1:]).lower()  # motor / no_fault / sensors / wind / load / motor_1 ...
    top_fault = {"motor_1": "motor", "motor_2": "motor", "nofault": "no_fault", "prop": "propeller"}.get(
        top_fault, top_fault
    )
    # status folder = the first folder below that is not a repeat of the top name
    mid = [p for p in rel[1:-1] if p.lower() != top.lower()]
    status_folder = mid[0] if mid else ""
    toks = status_folder.lower().split("-")
    status = toks[0] if toks and toks[0] in STATUS else next((s for s in toks if s in STATUS), None)
    sub_fault = toks[1] if len(toks) > 1 else None  # e.g. acce-acce = status acce, fault accelerometer
    fault_folder = FOLDER_FAULT.get(sub_fault) if sub_fault else FOLDER_FAULT.get(top_fault)
    case = rel[-1]
    m = re.search(r"(\d{10})$", case)
    case_id_code = m.group(1) if m else None
    code = {}
    if case_id_code:
        code = {
            "subset_code": int(case_id_code[0]),
            "status_code": int(case_id_code[1]),
            "fault_code": int(case_id_code[2:4]),
            "seq": int(case_id_code[4:]),
        }
    return {
        "case_dir": case_dir,
        "subset": subset,
        "top": top,
        "status_folder": status_folder,
        "status": status,
        "fault_folder": fault_folder,
        "case": case,
        **code,
    }


def read_testinfo(case_dir: str) -> dict:
    xl = glob.glob(os.path.join(case_dir, "TestInfo*.xlsx"))
    cs = glob.glob(os.path.join(case_dir, "TestInfo.csv"))
    if xl:
        x = pd.read_excel(xl[0], header=None)
        kv = dict(zip(x[0].astype(str).str.strip(), x[1]))
    elif cs:
        rows = []
        import csv

        with open(cs[0], newline="") as fh:
            for r in csv.reader(fh):
                if r:
                    rows.append((r[0].strip(), ",".join(r[1:]).strip()))
        kv = dict(rows)
    else:
        return {}

    def num(v):
        try:
            return float(v)
        except Exception:
            return np.nan

    seq_raw = str(kv.get("Control Sequence", ""))
    seq = re.findall(r"'([^']*)'", seq_raw)
    fid_raw = str(kv.get("Fault ID", ""))
    fids = [int(float(v)) for v in re.findall(r"[-+]?\d+\.?\d*", fid_raw)]
    par_raw = str(kv.get("Fault parameter", kv.get("Fault Parameter", "")))
    pars = [float(v) for v in re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", par_raw)]
    return {
        "testinfo_case_id": num(kv.get("Real Flight case ID", kv.get("Case ID"))),
        "control_sequence": seq,
        "fault_ids": fids,
        "fault_param_xlsx": pars,
        "t_inject_rel": num(kv.get("Fault injection time")),
        "t_end_rel": num(kv.get("Test end time")),
        "testinfo_file": (xl or cs)[0],
    }


def fault_commands_from_sequence(seq: list[str]) -> list[dict]:
    """Fault commands are '2,6,<fault_id>,<params...>' entries of the control sequence."""
    out = []
    for s in seq:
        toks = [t for t in s.split(",") if t.strip() != ""]
        if len(toks) >= 3 and toks[0].strip() == "2" and toks[1].strip() == "6":
            fid = int(float(toks[2]))
            params = [_safe_float(t) for t in toks[3:]]
            out.append({"fault_id": fid, "params": params, "raw": s, "malformed": any(np.isnan(v) for v in params)})
    return out


def _safe_float(tok: str) -> float:
    """Tolerate typos in the control sequence such as '0.0.66' (recorded as NaN, raw string kept)."""
    try:
        return float(tok)
    except ValueError:
        return float("nan")


def decode_motor_params(params: list[float]) -> dict:
    """See module docstring. Returns mode, efficiencies (final), timing."""
    if not params:
        return {"fault_mode": None}
    mode = int(round(params[0]))
    if mode == 1 and len(params) >= 5:
        return {"fault_mode": "step", "eff": params[1:5]}
    if mode == 2 and len(params) >= 13:
        trip = [params[1 + 3 * i : 4 + 3 * i] for i in range(4)]
        return {
            "fault_mode": "ramp",
            "eff": [t[1] for t in trip],
            "eff_start": [t[0] for t in trip],
            "ramp_s": [t[2] for t in trip],
        }
    if mode == 11 and len(params) >= 7:
        return {"fault_mode": "pulse", "pulse_period_s": params[1], "pulse_duration_s": params[2], "eff": params[3:7]}
    return {"fault_mode": f"mode{mode}", "params_raw": params}


def case_metadata(case_dir: str, root: str) -> dict:
    m = folder_meta(case_dir, root)
    m.update(read_testinfo(case_dir))
    cmds = fault_commands_from_sequence(m.get("control_sequence", []))
    m["n_fault_cmds"] = len(cmds)
    fid = cmds[0]["fault_id"] if cmds else (m["fault_ids"][0] if m.get("fault_ids") else None)
    m["fault_id"] = fid
    m["fault_type_id"] = FAULT_ID_NAME.get(fid, "no_fault" if fid is None else f"id{fid}")
    m["fault_variant"] = fid
    m["seq_malformed"] = bool(cmds and cmds[0]["malformed"])
    if fid == 123450 and cmds:
        pr = cmds[0]["params"] if not cmds[0]["malformed"] else m.get("fault_param_xlsx", [])
        m.update(decode_motor_params(pr))
    elif cmds:
        m["fault_params"] = cmds[0]["params"]
    m["ulg"] = sorted(glob.glob(os.path.join(case_dir, "**", "*.ulg"), recursive=True))
    m["has_wind_csv"] = os.path.exists(os.path.join(case_dir, "wind_data.csv"))
    m["has_truedata"] = os.path.isdir(os.path.join(case_dir, "TrueData"))
    return m
