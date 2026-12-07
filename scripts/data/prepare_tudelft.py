"""Parse the TU Delft propeller-damage flights into the flight cache, write the flight index and the leave-one-date-out
splits. Data: 4TU.ResearchData, doi 10.4121/308d8c70-cc88-45fb-b16a-5bd80531beef.v2.

One CSV = one flight; the damage is present from takeoff, so there is no onset. Conversions:
  * time: DragonFly timeUs (about 507 Hz), HoverFly "time (s)" (about 253 Hz); t starts at 0
  * gyro and accelerometer: DragonFly body FRD; HoverFly Betaflight board frame FLU, converted to FRD (x, -y, -z)
  * attitude: DragonFly quaternion (body -> NED); HoverFly roll, pitch, heading -> FRD angles (roll, -pitch, heading)
  * velocity / position: DragonFly motion capture (NED); HoverFly has none (indoor, no GPS): velocity 0, height from
    the barometer
  * motors reordered to the PX4 quad-X order (0 FR, 1 RL, 2 FL, 3 RR) from the documented rotor map
  * actuation input u: with --actuation rpm (default, as in the paper) the measured rotor speed in thrust units,
    u = (omega / omega_ref)^2, so thrust a1 u = k omega^2; with --actuation command the logged motor command
    (DragonFly 0-1, HoverFly DShot 48-2047 scaled to 0-1). omega_ref is a per-vehicle scale (absorbed by a1).
    HoverFly omega from Betaflight eRPM telemetry with 14 motor poles (ratios only)
  * every native-rate signal is low-passed (4th-order Butterworth, 25 Hz, zero phase) and sampled at 100 Hz
  * in flight: DragonFly 0.3 m above the start height or mean u > 0.15; HoverFly 0.3 m (barometer) or mean u > 0.30;
    gaps up to 3 s closed; the longest run is the flight
  * label 1 for the whole flight of a damaged or loose propeller; a nominal onset 3 s after the in-flight start is used
    for scoring (t_rel)

Index: subset Real, status = maneuver class, fault_type motor (damaged or loose propeller) or no_fault, eff = 4-vector
with 1 - tip loss on the damaged rotor (0.95 for a loose propeller; a location marker for the isolation metric).

Splits (one per vehicle and held-out date; DragonFly 8, HoverFly 5): test = every flight of the held-out date; the other
dates are split by date into fit and calibration, the calibration dates holding about a third of the healthy flights
(exhaustive over date subsets, ties broken by a generator seeded with the fold index). Nothing is validated on TU Delft.

Input:  <LOUPE_DATA>/tudelft/{flight_dragonfly_exp, flight_hoverfly_exp}
Output: <LOUPE_CACHE>/tudelft/{index.csv, flights/, meta/}, splits/TD_<vehicle>_<date>.json

Example:
    python scripts/data/prepare_tudelft.py --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, savgol_filter, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from loupe.data import data_root, dataset_dir, splits_dir

FS = 100.0
AA_HZ = 25.0
PERM = (1, 2, 3, 0)            # PX4 motor j <- CSV column PERM[j]
POLES = 14                     # HoverFly motor pole count (only ratios of omega are used)
SETTLE = 3.0                   # s after the in-flight start: nominal onset of a damaged flight
OMEGA_REF = {"DragonFly": 3600.0, "HoverFly": 2400.0}   # rad/s
LOC_TO_PX4 = {"Front right": 0, "Aft left": 1, "Front left": 2, "Aft right": 3}
VEHICLES = {"DragonFly": "flight_dragonfly_exp", "HoverFly": "flight_hoverfly_exp"}


def euler_to_quat(roll, pitch, yaw):
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], 1)


def quat_to_R(q):
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def resample(tg, t, y, aa=True):
    """Zero-phase low-pass at the native rate (when faster than the grid), then linear sampling on tg."""
    y = np.asarray(y, float)
    if y.ndim == 1:
        y = y[:, None]
    out = np.full((len(tg), y.shape[1]), np.nan)
    fsn = 1.0 / np.median(np.diff(t))
    for k in range(y.shape[1]):
        yk = y[:, k]
        ok = np.isfinite(yk)
        if ok.sum() < 16:
            continue
        if not ok.all():
            yk = np.interp(t, t[ok], yk[ok])
        if aa and fsn > 1.05 * FS and len(t) > 64:
            tn = np.arange(t[0], t[-1], 1.0 / fsn)
            yk = sosfiltfilt(butter(4, AA_HZ, fs=fsn, output="sos"), np.interp(tn, t, yk))
            out[:, k] = np.interp(tg, tn, yk)
        else:
            out[:, k] = np.interp(tg, t, yk)
    return out


def close_gaps(m, max_gap):
    m = m.copy()
    if not m.any():
        return m
    e = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    st, en = np.where(e == 1)[0], np.where(e == -1)[0]
    for a, b in zip(en[:-1], st[1:]):
        if b - a <= max_gap:
            m[a:b] = True
    return m


def flight_list(raw):
    rows = []
    for veh, d in VEHICLES.items():
        fl = pd.read_csv(raw / d / f"{veh}_file_log.csv")
        fidinfo = json.load(open(raw / d / "FIDINFO.json"))
        for _, r in fl.iterrows():
            f = f"FID{int(r['Flight ID']):04d}"
            dmg = fidinfo[f]["dmg"]
            date = str(r["OB Path"]).split("/")[-1]
            m = re.search(r"(\d+)%", dmg)
            sev = int(m.group(1)) if m else (-1 if "Loose" in dmg else 0)
            if dmg.startswith("No damage"):
                sev = 0
            man = re.search(r"\((.*)\)", dmg)
            man = man.group(1) if man else "hover"
            loc = fidinfo[f]["location"] if sev != 0 else ""
            rows.append(dict(flight_id=f"Real_TUD_{veh}_{f}", vehicle=veh, date=date, fid=f,
                             path=str(raw / d / "Onboard" / date / f"{r['Onboard Name']}.csv"), sev=sev, loc=loc,
                             damaged_px4=LOC_TO_PX4.get(loc, -1), maneuver=man, fan=int("+F" in man or "WIND" in date),
                             comments=str(r.get("Comments", "")) if pd.notna(r.get("Comments", np.nan)) else ""))
    return pd.DataFrame(rows)


def read_vehicle_csv(row):
    """Native-rate signals of one flight in the FRD / NED conventions of the flight cache."""
    d = pd.read_csv(row["path"], skipinitialspace=True, low_memory=False)
    d.columns = [c.strip() for c in d.columns]
    if row["vehicle"] == "DragonFly":
        t = d["timeUs"].to_numpy(float) * 1e-6
        gyro = d[[f"gyroADC[{k}]" for k in range(3)]].to_numpy(float)
        acc = d[[f"accSmooth[{k}]" for k in range(3)]].to_numpy(float)
        q = d[[f"quat[{k}]" for k in range(4)]].to_numpy(float)
        vel = d[[f"extVel[{k}]" for k in range(3)]].to_numpy(float)
        pos = d[[f"extPos[{k}]" for k in range(3)]].to_numpy(float)
        mot = d[[f"motor[{k}]" for k in range(4)]].to_numpy(float)
        om = d[[f"omega[{k}]" for k in range(4)]].to_numpy(float)
        volt = d["vbatLatest"].to_numpy(float) * 0.01
        cur = d["amperageLatest"].to_numpy(float) * 0.01
    else:
        t = d["time (s)"].to_numpy(float)
        g = d[["gyroADC[0] (rad/s)", "gyroADC[1] (rad/s)", "gyroADC[2] (rad/s)"]].to_numpy(float)
        gyro = np.stack([g[:, 0], -g[:, 1], -g[:, 2]], 1)
        a = d[["accSmooth[0] (m/s/s)", "accSmooth[1] (m/s/s)", "accSmooth[2] (m/s/s)"]].to_numpy(float)
        acc = np.stack([a[:, 0], -a[:, 1], -a[:, 2]], 1)
        roll, pitch = np.deg2rad(d["roll"].to_numpy(float)), -np.deg2rad(d["pitch"].to_numpy(float))
        q = euler_to_quat(roll, pitch, np.unwrap(np.deg2rad(d["heading"].to_numpy(float))))
        vel = np.zeros((len(t), 3))
        baro = d["BaroAlt (cm)"].to_numpy(float) * 0.01
        pos = np.stack([np.zeros(len(t)), np.zeros(len(t)), -baro], 1)
        mot = np.clip((d[[f"motor[{k}]" for k in range(4)]].to_numpy(float) - 48.0) / 1999.0, 0, 1)
        om = d[[f"debug[{k}]" for k in range(4)]].to_numpy(float) * 100.0 / (POLES / 2) * 2 * np.pi / 60.0
        volt = d["vbatLatest (V)"].to_numpy(float)
        cur = d["amperageLatest (A)"].to_numpy(float)
    return t, gyro, acc, q, vel, pos, mot, om, volt, cur


def parse_one(row, actuation="rpm"):
    veh = row["vehicle"]
    t, gyro, acc, q, vel, pos, mot, om, volt, cur = read_vehicle_csv(row)
    dt = np.diff(t)
    meta = {"flight_id": row["flight_id"], "vehicle": veh, "native_hz": float(1.0 / np.median(dt)), "actuation": actuation}
    keep = np.concatenate([[True], dt > 0])
    t, gyro, acc, q, vel, pos, mot, om, volt, cur = (x[keep] for x in (t, gyro, acc, q, vel, pos, mot, om, volt, cur))
    t = t - t[0]
    tg = np.arange(0.0, t[-1], 1.0 / FS)
    Q = resample(tg, t, q, aa=False)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    W, F, V, P = resample(tg, t, gyro), resample(tg, t, acc), resample(tg, t, vel), resample(tg, t, pos)
    U = resample(tg, t, mot[:, list(PERM)])
    OM = resample(tg, t, om[:, list(PERM)])
    out = {"t": tg}
    for i, a_ in enumerate("xyz"):
        out[f"fb_{a_}"] = F[:, i]
        out[f"w_{a_}"] = W[:, i]
    for i, a_ in enumerate("wxyz"):
        out[f"q_{a_}"] = Q[:, i]
    for i, a_ in enumerate(["vx", "vy", "vz"]):
        out[a_] = V[:, i]
    for i, a_ in enumerate("xyz"):
        out[a_] = P[:, i]
    for i in range(4):
        out[f"ctrl_{i}"] = np.full(len(tg), np.nan)
        out[f"u_{i}"] = U[:, i]
        out[f"u_pwm_{i}"] = U[:, i]
        out[f"u_real_{i}"] = U[:, i]
        out[f"omega_{i}"] = OM[:, i]
    out["voltage_v"] = resample(tg, t, volt, aa=False)[:, 0]
    out["current_a"] = resample(tg, t, cur, aa=False)[:, 0]
    df = pd.DataFrame(out)
    vb = np.einsum("nji,nj->ni", quat_to_R(Q), V)
    for i, a_ in enumerate("xyz"):
        df[f"vb_{a_}"] = vb[:, i]
        df[f"wdot_{a_}"] = savgol_filter(df[f"w_{a_}"].to_numpy(), 11, 3, deriv=1, delta=1.0 / FS)
    df["P_elec"] = df["voltage_v"] * df["current_a"]
    um = U.mean(1)     # in flight from the logged commands
    z = df["z"].to_numpy()
    z0 = np.nanmedian(z[: int(FS)]) if np.isfinite(z[: int(FS)]).any() else np.nan
    m = (um > (0.15 if veh == "DragonFly" else 0.30)) | np.nan_to_num(z0 - z > 0.3, nan=False)
    m = close_gaps(m, int(3 * FS))
    df["armed"] = um > 0.02
    df["inflight"] = m
    meta["t_inflight"] = None
    if m.any():
        e = np.diff(np.concatenate([[0], m.astype(int), [0]]))
        st, en = np.where(e == 1)[0], np.where(e == -1)[0]
        k = int(np.argmax(en - st))
        meta["t_inflight"] = [float(tg[st[k]]), float(tg[en[k] - 1])]
    meta["duration_s"] = float(tg[-1])
    meta["has_velocity"] = veh == "DragonFly"
    df["label"] = float(row["sev"] != 0)
    meta["t_inject"] = (meta["t_inflight"][0] + SETTLE) if (row["sev"] != 0 and meta["t_inflight"]) else None
    df["t_rel"] = (df["t"] - meta["t_inject"]) if meta["t_inject"] is not None else np.nan
    for c in df.columns:
        if c not in ("t", "armed", "inflight"):
            df[c] = df[c].astype(np.float32)
    if actuation == "rpm":   # thrust units from the stored rotor speed
        for i in range(4):
            u = (df[f"omega_{i}"].to_numpy(float) / OMEGA_REF[veh]) ** 2
            df[f"u_{i}"], df[f"u_pwm_{i}"], df[f"u_real_{i}"] = u, u, u
    return df, meta


def work(args):
    row, out, actuation = args
    pq, mj = out / "flights" / f"{row['flight_id']}.parquet", out / "meta" / f"{row['flight_id']}.json"
    if pq.exists() and mj.exists():
        return row["flight_id"], json.load(open(mj))
    df, meta = parse_one(row, actuation)
    df.to_parquet(pq, index=False)
    json.dump(meta, open(mj, "w"), indent=1)
    return row["flight_id"], meta


def index_rows(fl, meta):
    rows = []
    for r in fl.itertuples():
        m = meta[r.flight_id]
        ti = m["t_inflight"]
        dam = r.sev != 0
        eff = [1.0] * 4
        if dam and r.damaged_px4 >= 0:
            eff[int(r.damaged_px4)] = 0.95 if r.sev == -1 else 1 - r.sev / 100.0
        man = r.maneuver
        status = "hover" if man == "hover" else ("circle" if man.upper().startswith("CIR") or man.startswith("circle") else "setpoint")
        rows.append(dict(flight_id=r.flight_id, subset="Real", ok=True, status=status, maneuver=man, vehicle=r.vehicle, date=r.date,
                         fault_type="motor" if dam else "no_fault", fault_mode="prop_damage" if dam else "",
                         eff=json.dumps(eff) if dam else "", rc_t_inject=(ti[0] + SETTLE) if dam else np.nan,
                         rc_t_end_inject=ti[1] if dam else np.nan, airframe_mm=155, sev=r.sev, damaged_px4=r.damaged_px4,
                         fan=r.fan, fault_id=np.nan, inflight_s=ti[1] - ti[0], duration_s=m["duration_s"],
                         has_velocity=m["has_velocity"], comments=r.comments))
    return pd.DataFrame(rows)


def make_splits(rec, out_dir):
    """Leave-one-date-out splits per vehicle (see the module docstring)."""
    os.makedirs(out_dir, exist_ok=True)
    for veh, g in rec.groupby("vehicle"):
        dates = sorted(g.date.unique())
        nh = g[g.fault_type == "no_fault"].groupby("date").size().reindex(dates, fill_value=0)
        for k, d in enumerate(dates):
            train = [x for x in dates if x != d]
            tot = int(nh[train].sum())
            cand = [x for x in train if nh[x] > 0]
            best = []
            for mask in range(1, 2 ** len(cand)):
                cs = [x for i, x in enumerate(cand) if mask >> i & 1]
                n_ = int(nh[cs].sum())
                if n_ > tot - n_ or len(cs) == len(cand):
                    continue
                best.append((abs(n_ - tot / 3), cs))
            dmin = min(b[0] for b in best)
            ties = [b[1] for b in best if b[0] == dmin]
            cal = ties[int(np.random.default_rng(k).integers(len(ties)))]
            fit = [x for x in train if x not in cal]
            te = g[g.date == d]
            sp = {"name": f"TD_{veh}_{d}", "vehicle": veh, "test_date": d,
                  "fit": g[g.date.isin(fit)].flight_id.tolist(), "cal": g[g.date.isin(cal)].flight_id.tolist(),
                  "val_healthy": [], "val_anom": [], "val_other": [],
                  "test_healthy": te[te.fault_type == "no_fault"].flight_id.tolist(),
                  "test_anom": te[te.fault_type == "motor"].flight_id.tolist(), "test_other": [],
                  "test_days": [d], "role_days": {"fit": fit, "cal": cal}}
            sp["summary"] = {"fit": len(sp["fit"]), "cal": len(sp["cal"]), "fit_healthy": int(nh[fit].sum()),
                             "cal_healthy": int(nh[cal].sum()), "test_healthy": len(sp["test_healthy"]), "test_anom": len(sp["test_anom"])}
            json.dump(sp, open(os.path.join(out_dir, f"{sp['name']}.json"), "w"), indent=1)
            print(sp["name"], sp["summary"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--actuation", default="rpm", choices=["rpm", "command"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--splits-out", default=None, help="default: the repository's splits/ folder")
    a = ap.parse_args()
    raw = Path(data_root()) / "tudelft"
    out = Path(dataset_dir("tudelft"))
    (out / "flights").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    fl = flight_list(raw)
    assert fl.flight_id.is_unique
    with ProcessPoolExecutor(a.workers) as ex:
        meta = dict(ex.map(work, [(r, out, a.actuation) for r in fl.to_dict("records")]))
    rec = index_rows(fl, meta)
    rec.to_csv(out / "index.csv", index=False)
    print(len(rec), "flights ->", out)
    make_splits(rec, a.splits_out or splits_dir())


if __name__ == "__main__":
    main()
