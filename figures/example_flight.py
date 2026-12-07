"""Fig. 2: a rotor fault hidden by the control loop, one real flight (RflyMAD real, hover, rotors 1, 2 and 4 lose 10 %
thrust; test flight of R0_f0). Four strips on one time axis, fault period shaded: motor commands, body rates, and the
CUSUM statistic of the physics-residual detector and of LOUPE divided by their thresholds (recomputed from the stored
window scores without the reset after an alarm; alarm when > 1)."""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt

import style as st
from loupe.data import load_flight, run_dir

SPLIT, FID, FAULTY = "R0_f0", "Real_hover_motor_31_1", (0, 1, 3)
T0, T1 = -5, 10


def statistic(windows, fid, h, drift):
    w = pd.read_parquet(windows)
    w = w[w.flight_id == fid].sort_values("t_end")
    c, out = 0.0, []
    for z in w.z.to_numpy():
        c = max(0.0, c + z - drift)
        out.append(c / h)
    return w.t_end.to_numpy(), np.array(out)


def main():
    st.setup()
    head, phys = run_dir(SPLIT, "heads", "loupe"), run_dir(SPLIT, "detectors", "physres")
    P = pd.read_csv(os.path.join(head, "detect", "per_flight.csv")).set_index("flight_id").loc[FID]
    ti, delay = float(P.t_inject), float(P.delay_alarm)
    d = load_flight(FID)
    d = d[(d.t > ti + T0 - 1) & (d.t < ti + T1 + 1)]
    t = d.t.to_numpy() - ti
    tu, su = statistic(
        os.path.join(head, "detect", "windows.parquet"),
        FID,
        json.load(open(os.path.join(head, "detector.json")))["h"],
        3.0,
    )
    tp, sp = statistic(
        os.path.join(phys, "detect", "windows.parquet"),
        FID,
        json.load(open(os.path.join(phys, "detector.json")))["h"],
        1.5,
    )
    tu, tp = tu - ti, tp - ti

    fig, axs = plt.subplots(
        4,
        1,
        figsize=(st.W1 * st.MM, 74 * st.MM),
        sharex=True,
        gridspec_kw={"height_ratios": [1.15, 0.85, 0.62, 0.62], "hspace": 0.16},
    )
    fig.subplots_adjust(left=0.165, right=0.975, top=0.93, bottom=0.115)
    for a in axs:
        a.axvspan(0, T1, color=st.FAULT_BG, lw=0, zorder=0)
    axs[0].text(
        0.25,
        1.03,
        "Rotors 1, 2, and 4 lose thrust",
        transform=axs[0].get_xaxis_transform(),
        ha="left",
        va="bottom",
        fontsize=6.5,
        color=st.C_FAULT,
    )
    ax = axs[0]
    ax.plot(t, d["u_2"], color=st.INK3, lw=0.9)
    for i in FAULTY:
        ax.plot(t, d[f"u_{i}"], color=st.C_FAULT, lw=0.9)
    ax.set_ylabel("Motor\ncommand")
    ax.set_ylim(0, 0.7)
    ax.set_yticks([0, 0.3, 0.6])
    ax.text(T0 + 0.2, d["u_0"][t < -1].mean() - 0.035, "Rotor 1", va="top", ha="left", fontsize=6.3, color=st.C_FAULT)
    ax.text(
        T0 + 0.2,
        d[["u_1", "u_3"]][t < -1].to_numpy().mean() + 0.035,
        "Rotors 2, 4",
        va="bottom",
        ha="left",
        fontsize=6.3,
        color=st.C_FAULT,
    )
    ax.text(
        T1 - 0.2,
        d["u_2"][(t > 5) & (t < 10)].mean() - 0.035,
        "Rotor 3",
        va="top",
        ha="right",
        fontsize=6.3,
        color=st.INK2,
    )
    ax = axs[1]
    ax.plot(t, d.w_y, color=st.INK3, lw=0.7)
    ax.plot(t, d.w_x, color=st.INK, lw=0.7)
    ax.set_ylabel("Body rate\n(rad s$^{-1}$)")
    ax.set_ylim(-1, 1.1)
    ax.set_yticks([-1, 0, 1])
    ax.text(T0 + 0.2, 0.55, "Roll", fontsize=6.3, va="center", ha="left")
    ax.text(T0 + 1.6, 0.55, "Pitch", fontsize=6.3, va="center", ha="left", color=st.INK2)
    first = np.argmax(su > 1) if (su > 1).any() else len(su)
    for ax, tt, ss, col, tint, name, stop in (
        (axs[2], tp, sp, st.C_PHY, "#c9e9dc", "Physics\nresidual", None),
        (axs[3], tu, su, st.C_LOUPE, "#c6dff0", "LOUPE", first),
    ):
        m = tt <= T1
        if stop is not None:
            m &= np.arange(len(tt)) <= stop
        y = np.minimum(ss[m], 1.15)
        ax.fill_between(tt[m], 0, y, step="post", color=tint, lw=0, zorder=1)
        ax.plot(tt[m], y, color=col, lw=1.1, drawstyle="steps-post")
        ax.axhline(1, color=st.INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.set_ylim(0, 1.3)
        ax.set_yticks([0, 1])
        ax.set_ylabel(name)
    axs[2].text(T1 - 0.1, 1.06, "Alarm threshold", fontsize=6.3, ha="right", va="bottom", color=st.INK2)
    axs[2].text(T1 - 0.1, 0.25, "No alarm", fontsize=6.5, ha="right", va="bottom")
    ax = axs[3]
    ax.plot(delay, 1.0, marker="v", ms=4.5, color=st.C_LOUPE, mec="white", mew=0.4, zorder=5, clip_on=False)
    ax.text(delay + 0.35, 0.55, f"Alarm at {delay:.1f} s", fontsize=6.5, ha="left", va="center")
    for a in axs[1:]:
        a.axvline(delay, color=st.C_LOUPE, lw=0.6, ls=(0, (1, 1.2)), zorder=1)
    ax.set_xlabel("Time from fault onset (s)")
    ax.set_xlim(T0, T1)
    ax.set_xticks([-5, 0, 5, 10])
    fig.align_ylabels(axs)
    st.save(fig, "fig2_example_flight")


if __name__ == "__main__":
    main()
