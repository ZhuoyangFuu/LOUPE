"""Fig. 4: detection within 30 s against false alarms per hour on the test flights, one threshold swept over all folds
of a condition (results/curves.csv). Curve = highest detection among thresholds whose test false-alarm rate is at
most x; filled marker = the calibrated threshold (results/calibrated.csv). Conditions with new maneuvers or new days."""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt

import style as st

PANELS = [
    ("Real, new days", "RflyMAD real, new days"),
    ("Real, new maneuvers", "RflyMAD real, new maneuvers"),
    ("SIL, new maneuvers", "PX4 SIL, new maneuvers"),
    ("HIL, new maneuvers", "PX4 HIL, new maneuvers"),
]
METHODS = [("Physics residual", st.C_PHY), ("Raw-signal head", st.C_RAW), ("LOUPE", st.C_LOUPE)]
X0, X1 = 0.1, 300.0  # zero alarms are drawn at X0


def envelope(g):
    g = g.assign(fa=np.maximum(g.fa, X0)).sort_values("fa")
    xs = np.unique(g.fa.to_numpy())
    ys = np.array([g[g.fa <= x].det30.max() for x in xs])
    return np.r_[xs, X1], 100 * np.r_[ys, ys[-1]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    st.setup()
    C = pd.read_csv(os.path.join(a.results, "curves.csv"))
    K = pd.read_csv(os.path.join(a.results, "calibrated.csv"))
    fig, axs = plt.subplots(2, 2, figsize=(st.W1 * st.MM, 52 * st.MM), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.18, top=0.87, wspace=0.12, hspace=0.48)
    for ax, (cond, title) in zip(axs.flat, PANELS):
        for m, c in METHODS:
            g = C[(C.method == m) & (C.condition == cond)]
            if not len(g):
                continue
            x, y = envelope(g)
            ax.step(x, y, where="post", color=c, lw=1.1, label=m, zorder=3 if m == "LOUPE" else 2)
            k = K[(K.method == m) & (K.condition == cond)]
            if len(k):
                ax.plot(
                    max(k.fa.iloc[0], X0),
                    100 * k.det30.iloc[0],
                    "o",
                    ms=3.2,
                    color=c,
                    mec="white",
                    mew=0.4,
                    zorder=4,
                    clip_on=False,
                )
        ax.axvline(1.0, color=st.INK3, lw=0.5, ls=(0, (3, 2)), zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(X0, X1)
        ax.set_ylim(40, 102)
        ax.set_title(title, fontsize=6.3, loc="left")
        ax.set_xticks([0.1, 1, 10, 100])
        ax.set_xticklabels(["0", "1", "10", "100"])
        ax.set_yticks([40, 70, 100])
    for ax in axs[1]:
        ax.set_xlabel("False alarms per hour")
    fig.text(0.015, 0.525, "Detected in 30 s (%)", rotation=90, va="center", ha="left")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.0), handlelength=1.4)
    st.save(fig, "fig4_matched")


if __name__ == "__main__":
    main()
