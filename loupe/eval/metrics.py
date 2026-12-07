"""Evaluation of per-window detector outputs: AUROC, detection delays, false alarms, isolation, matched-FA sweep."""

from __future__ import annotations

import json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

from ..detect.cusum import cusum


def implied_thrust_fraction(e, pwm=1300.0):
    """RflyMAD scales the full PWM by e when it injects a motor fault: the real thrust fraction at a typical command."""
    return float((((e * pwm - 1000) / 950) ** 1.5) / (((pwm - 1000) / 950) ** 1.5)) if e * pwm > 1000 else 0.0


def label_windows(W, tin, tend):
    """y = 1 fault windows, 0 healthy, -1 excluded (straddling injection or post-fault)."""
    y = np.zeros(len(W), np.int8)
    if np.isfinite(tin):
        y[(W.t_start >= tin) & (W.t_end <= (tend if np.isfinite(tend) else 1e9))] = 1
        y[(W.t_end > tin) & (W.t_start < tin)] = -1
        if np.isfinite(tend):
            y[W.t_end > tend] = -1
    return y


def poisson_ci(k, hours, conf=0.95):
    """Exact (Garwood) interval for an alarm rate per hour from k alarms in `hours`."""
    from scipy.stats import chi2

    a = 1 - conf
    lo = 0.0 if k == 0 else chi2.ppf(a / 2, 2 * k) / 2
    hi = chi2.ppf(1 - a / 2, 2 * k + 2) / 2
    return [float(lo / max(hours, 1e-9)), float(hi / max(hours, 1e-9))]


def parse_eff(r):
    """Per-motor efficiency vector of a motor-fault flight (index column `eff`; `rc_ctrl_min` is 0 for SIL pulses)."""
    for c in ("eff", "rc_ctrl_min"):
        v = getattr(r, c, None) if not isinstance(r, dict) else r.get(c)
        try:
            e = np.array(json.loads(str(v).replace("'", '"')), float)
            if e.size == 4 and np.isfinite(e).all() and e.max() > 0:
                return e
        except Exception:
            pass
    return None


def per_flight_record(W, r, kind, fid, step_s, lam_tau=0.05, event_class=None):
    tin = r.rc_t_inject if kind != "healthy" and np.isfinite(r.rc_t_inject) else np.nan
    tend = r.rc_t_end_inject if kind != "healthy" and np.isfinite(r.rc_t_end_inject) else np.nan
    rec = {
        "flight_id": fid,
        "kind": kind,
        "fault_type": r.fault_type,
        "fault_mode": r.fault_mode,
        "status": r.status,
        "airframe_mm": r.airframe_mm,
        "n_windows": len(W),
        "hours": len(W) * step_s / 3600,
        "t_inject": tin,
        "t_end_inject": tend,
    }
    pre = W[W.t_end < tin] if np.isfinite(tin) else W
    rec["alarms_pre"] = int(pre.alarm.sum())
    rec["anom_verdicts_pre"] = int((pre.verdict == "anomaly").sum()) if "verdict" in W else 0
    rec["hours_pre"] = len(pre) * step_s / 3600
    flag = (
        W["sat_flag"] if "sat_flag" in W else pd.Series(False, index=W.index)
    )  # saturation flag on alarms (pipeline.detect)
    rec["sat_flagged_pre"] = int(flag[pre.index].sum())
    if np.isfinite(tin):
        post = W[(W.t_end >= tin) & (W.t_end <= (tend if np.isfinite(tend) else 1e9))]
        rec["alarms_post"] = int(post.alarm.sum())
        rec["anom_verdicts_post"] = int((post.verdict == "anomaly").sum()) if "verdict" in W else 0
        rec["hours_post"] = len(post) * step_s / 3600
        rec["sat_flagged_post"] = int(flag[post.index].sum())
        rec["rotor_unflagged_post"] = (
            int(((post.verdict == "anomaly") & ~flag[post.index]).sum()) if "verdict" in W else 0
        )
        al = post[post.alarm]
        fa = post[post.verdict == "anomaly"] if "verdict" in W else al
        rec["t_first_alarm"] = float(al.t_end.iloc[0]) if len(al) else np.nan
        rec["t_first_anom"] = float(fa.t_end.iloc[0]) if len(fa) else np.nan
        rec["delay_alarm"] = rec["t_first_alarm"] - tin
        rec["delay_anom"] = rec["t_first_anom"] - tin
        rec["motor_idx_at_detect"] = int(al.motor_idx.iloc[0]) if (len(al) and "motor_idx" in W) else -1
        rec["verdict_at_detect"] = str(al.verdict.iloc[0]) if (len(al) and "verdict" in W) else ""
        rec["sat_flag_at_detect"] = bool(flag[al.index[0]]) if len(al) else False
        eff = (
            parse_eff(r) if r.fault_type == "motor" else None
        )  # SIL propeller params (0.4-0.5 on all motors) have no documented meaning: detection only
        if eff is not None:
            rec["motor_true"] = int(np.argmin(eff))
            rec["eff"] = float(eff.min())
            rec["n_motors_faulty"] = int((eff < 0.999).sum())
            rec["thrust_frac"] = implied_thrust_fraction(rec["eff"])
            # multi-motor isolation: flagged set = motors with 1 - lambda > lam_tau (healthy calibration p99), median over 2 s from the first alarm
            if len(al) and "lam_0" in W:
                k0 = post.index.get_loc(al.index[0])
                lam = np.median(post[[f"lam_{i}" for i in range(4)]].to_numpy()[k0 : k0 + 4], 0)
                true_set = eff < 0.999
                pred_set = (1 - lam) > lam_tau
                rec["iso_exact"] = float((true_set == pred_set).all())
                u_ = (true_set | pred_set).sum()
                rec["iso_jaccard"] = float((true_set & pred_set).sum() / u_) if u_ else 1.0
                rec["iso_most_degraded"] = (
                    float(int(np.argmin(lam)) == int(np.argmin(eff))) if (eff == eff.min()).sum() == 1 else np.nan
                )
        else:
            rec["motor_true"] = -1
            rec["eff"] = np.nan
            rec["n_motors_faulty"] = -1
            rec["thrust_frac"] = np.nan
    rec["fault_id"] = float(getattr(r, "fault_id", np.nan)) if not isinstance(r, dict) else np.nan
    rec["event_class"] = event_class or ""
    return rec


def summarize(
    WA: pd.DataFrame,
    PF: pd.DataFrame,
    step_s: float,
    drift: float,
    hold: int,
    h: float,
    sweep_hs=(2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 70, 100),
) -> dict:
    S = {"n_flights": int(len(PF)), "h": h}
    H = PF[PF.kind == "healthy"]
    Am = PF[PF.kind == "anom"]
    S["far_healthy_alarms_per_h"] = float(H.alarms_pre.sum() / max(H.hours_pre.sum(), 1e-9))
    S["healthy_hours"] = float(H.hours_pre.sum())
    S["n_healthy_flights"] = int(len(H))
    S["far_preinjection_alarms_per_h"] = float(Am.alarms_pre.sum() / max(Am.hours_pre.sum(), 1e-9))
    S["preinjection_hours"] = float(Am.hours_pre.sum())
    # every negative window of the split (healthy flights + pre-injection part of fault flights) at the calibrated
    # threshold, with an exact Poisson interval
    k_all = int(PF.alarms_pre.sum())
    h_all = float(PF.hours_pre.sum())
    S["far_all_neg_per_h"] = k_all / max(h_all, 1e-9)
    S["far_all_neg_ci95"] = poisson_ci(k_all, h_all)
    S["alarms_all_neg"] = k_all
    S["neg_hours_all"] = h_all
    S["far_all_neg_anom_verdict_per_h"] = float(PF.anom_verdicts_pre.sum() / max(h_all, 1e-9))
    lab = WA[(WA.y >= 0) & (WA.kind != "other")]
    if lab.y.nunique() == 2:
        S["auroc_window_z"] = float(roc_auc_score(lab.y, lab.z))
        for c in ["s_anom", "s_res"]:
            if c in lab:
                S[f"auroc_window_{c}"] = float(roc_auc_score(lab.y, lab[c]))
        modes = lab.flight_id.map(PF.set_index("flight_id").fault_mode)
        neg = lab[lab.y == 0]
        for mode, g in lab[(lab.kind == "anom") & (lab.y == 1)].groupby(modes):
            S[f"auroc_window_z_{mode}"] = float(
                roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(g))], np.r_[neg.z, g.z])
            )

    def delay_stats(g, col):
        d = g[col]
        det_ = d.notna() & (d <= 30)
        return {
            "n": int(len(g)),
            "detected_30s_frac": float(det_.mean()) if len(g) else np.nan,
            "median_delay_s": float(d[det_].median()) if det_.any() else np.nan,
            "p90_delay_s": float(d[det_].quantile(0.9)) if det_.any() else np.nan,
        }

    S["delay_alarm"] = {m: delay_stats(g, "delay_alarm") for m, g in Am.groupby("fault_mode")}
    if "delay_anom" in Am:
        S["delay_anom_verdict"] = {m: delay_stats(g, "delay_anom") for m, g in Am.groupby("fault_mode")}
    S["delay_alarm_by_eff"] = {str(e): delay_stats(g, "delay_alarm") for e, g in Am.groupby("eff")}
    det_ok = Am[Am.motor_idx_at_detect >= 0] if "motor_idx_at_detect" in Am else Am.iloc[0:0]
    S["isolation_acc"] = (
        float((det_ok.motor_idx_at_detect == det_ok.motor_true).mean()) if len(det_ok) else np.nan
    )  # single-motor metric (ill-defined for multi-motor faults)
    for c in ("iso_jaccard", "iso_exact", "iso_most_degraded"):
        if c in Am:
            S[c] = float(Am[c].mean())
            S[f"{c}_by_n_motors"] = {
                str(int(k)): float(g[c].mean()) for k, g in Am.groupby("n_motors_faulty") if g[c].notna().any()
            }
    if "fault_type" in Am and Am.fault_type.nunique() > 1:
        S["delay_alarm_by_fault_type"] = {ft: delay_stats(g, "delay_alarm") for ft, g in Am.groupby("fault_type")}
    S["delay_alarm_all"] = delay_stats(Am, "delay_alarm")
    O = PF[PF.kind == "other"]
    if len(O):
        S["other_faults_alarm_rate_pre_per_h"] = {
            ft: float(g.alarms_pre.sum() / max(g.hours_pre.sum(), 1e-9)) for ft, g in O.groupby("fault_type")
        }
        if "alarms_post" in O:
            S["other_faults_alarm_rate_post_per_h"] = {
                ft: float(g.alarms_post.sum() / max(g.hours_post.sum(), 1e-9)) for ft, g in O.groupby("fault_type")
            }
            S["other_faults_anom_verdict_rate_post_per_h"] = {
                ft: float(g.anom_verdicts_post.sum() / max(g.hours_post.sum(), 1e-9))
                for ft, g in O.groupby("fault_type")
            }
            S["other_faults_hours_post"] = {ft: float(g.hours_post.sum()) for ft, g in O.groupby("fault_type")}
            S["other_faults_flights_with_alarm_post_frac"] = {
                ft: float((g.alarms_post > 0).mean()) for ft, g in O.groupby("fault_type")
            }
    if "event_class" in O and (O.event_class != "").any() and "alarms_post" in O:
        ev = {}
        for (cls, fid_), g in O[O.event_class != ""].groupby(["event_class", "fault_id"]):
            k = int(g.alarms_post.sum())
            hh = float(g.hours_post.sum())
            kv = int(g.anom_verdicts_post.sum())
            ev[f"{cls}|{int(fid_)}"] = {
                "n": int(len(g)),
                "hours_post": hh,
                "alarms_per_h": k / max(hh, 1e-9),
                "alarms_ci95": poisson_ci(k, hh),
                "flights_with_alarm": float((g.alarms_post > 0).mean()),
                "rotor_verdicts_per_h": kv / max(hh, 1e-9),
                "flights_with_rotor_verdict": float((g.anom_verdicts_post > 0).mean()),
            }
        for cls, g in O[O.event_class != ""].groupby("event_class"):
            k = int(g.alarms_post.sum())
            hh = float(g.hours_post.sum())
            kv = int(g.anom_verdicts_post.sum())
            ev[cls] = {
                "n": int(len(g)),
                "hours_post": hh,
                "alarms_per_h": k / max(hh, 1e-9),
                "alarms_ci95": poisson_ci(k, hh),
                "flights_with_alarm": float((g.alarms_post > 0).mean()),
                "rotor_verdicts_per_h": kv / max(hh, 1e-9),
                "rotor_verdicts_ci95": poisson_ci(kv, hh),
                "flights_with_rotor_verdict": float((g.anom_verdicts_post > 0).mean()),
            }
        S["events"] = ev
    # ---- matched-FA sweep on the stored z sequences (oracle: h tuned on the evaluated negatives) ----
    neg_seqs, pos = [], []
    pfi = PF.set_index("flight_id")
    for fid, g in WA.groupby("flight_id", sort=False):
        kind = g.kind.iloc[0]
        tin = pfi.loc[fid, "t_inject"]
        if kind == "healthy":
            neg_seqs.append(g.z.to_numpy())
        elif kind == "anom" and np.isfinite(tin):
            pre = g[g.t_end < tin]
            if len(pre) > 10:
                neg_seqs.append(pre.z.to_numpy())
            pos.append((fid, g.z.to_numpy(), g.t_end.to_numpy(), tin, pfi.loc[fid, "fault_mode"]))
    neg_hours = sum(len(z) for z in neg_seqs) * step_s / 3600
    sweep = []
    for hh in sweep_hs:
        fa = sum(cusum(z, hh, drift, hold)[1].sum() for z in neg_seqs) / max(neg_hours, 1e-9)
        dl = {}
        for fid, z, te, tin, mode in pos:
            C, al = cusum(z, hh, drift, hold)
            hit = np.where(al & (te >= tin))[0]
            dl.setdefault(mode, []).append(te[hit[0]] - tin if len(hit) else np.inf)
        row = {"h": hh, "far_per_h": float(fa)}
        for mode, v in dl.items():
            v = np.array(v)
            row[f"{mode}_det30"] = float((v <= 30).mean())
            row[f"{mode}_med_delay"] = float(np.median(v[v <= 30])) if (v <= 30).any() else np.nan
        allv = np.array([x for v in dl.values() for x in v])
        row["all_det30"] = float((allv <= 30).mean()) if len(allv) else np.nan
        row["all_med_delay"] = float(np.median(allv[allv <= 30])) if (allv <= 30).any() else np.nan
        sweep.append(row)
    S["matched_fa_sweep"] = sweep
    S["neg_hours_for_sweep"] = float(neg_hours)
    for tgt in (1.0, 5.0):
        ok = [r for r in sweep if r["far_per_h"] <= tgt]
        S[f"oracle_at_far_{int(tgt)}_per_h"] = ok[0] if ok else None
    return S
