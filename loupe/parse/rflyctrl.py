"""Fault-injection events from the RflyMAD custom ULog topic ``rfly_ctrl_lxl`` (id, mode, controls[0..15]).

id = 1500 (real) / 0 (sim) means no command; 123450-123459 / 123540-123549 are fault ids. The fault is active
while a fault id is present (step faults stay from the first fault message until the id returns to the default,
ramps update controls[0] every 0.1 s, pulses appear as 0.5 s bursts).
"""

from __future__ import annotations

import numpy as np
from pyulog import ULog


def is_fault_id(v) -> bool:
    return (123450 <= v <= 123459) or (123540 <= v <= 123549)


def injection_events(u: ULog, t0_us: float | None = None) -> dict:
    """Returns dict(t_inject, t_end_inject, fault_id, mode, n_bursts, bursts=[(t_on, t_off)], ctrl_first, ctrl_min)."""
    d = next((x for x in u.data_list if x.name == "rfly_ctrl_lxl"), None)
    if d is None:
        return {"has_rfly_ctrl": False}
    t0 = (u.start_timestamp if t0_us is None else t0_us) / 1e6
    t = d.data["timestamp"].astype(float) / 1e6 - t0
    ids = d.data["id"].astype(float)
    mode = d.data["mode"].astype(float)
    ctrl = np.stack([d.data[f"controls[{k}]"].astype(float) for k in range(6)], 1)
    on = np.array([is_fault_id(v) for v in ids])
    out = {"has_rfly_ctrl": True, "n_msgs": int(len(t))}
    if not on.any():
        out.update(t_inject=None, t_end_inject=None, fault_id=None, mode=None, n_bursts=0, bursts=[])
        return out
    edges = np.diff(np.concatenate([[0], on.astype(int), [0]]))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    bursts = [(float(t[s]), float(t[min(e, len(t) - 1)])) for s, e in zip(starts, ends)]
    i0 = starts[0]
    out.update(
        t_inject=float(t[i0]),
        t_end_inject=float(t[min(ends[-1], len(t) - 1)]),
        fault_id=int(ids[i0]),
        mode=int(mode[i0]),
        n_bursts=int(len(bursts)),
        bursts=bursts,
        ctrl_first=ctrl[i0, :4].round(4).tolist(),
        ctrl_min=ctrl[on, :4].min(0).round(4).tolist(),
        ctrl_last=ctrl[np.where(on)[0][-1], :4].round(4).tolist(),
        burst_duration_median_s=float(np.median([b - a for a, b in bursts])),
    )
    return out
