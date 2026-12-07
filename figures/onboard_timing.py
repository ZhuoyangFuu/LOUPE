"""Fig. 5(c): compute time of LOUPE per 0.5 s step on the vehicle computer, against the 500 ms until the next step.
Bar = median, tick = 99th percentile, triangle = slowest step. Inputs: replay runs of onboard/replay.py (fast mode),
one run with a single process and the runs made with every core busy.

Example:
    python figures/onboard_timing.py --one onboard/results/orin_R0_f0_fast --busy onboard/results/orin4_R0_f1_fast ...
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt

import style as st


def steps(dirs):
    return np.concatenate([pd.read_parquet(os.path.join(d, "windows.parquet")).ms_total.to_numpy() for d in dirs])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--one", nargs="+", required=True)
    ap.add_argument("--busy", nargs="+", required=True)
    a = ap.parse_args()
    st.setup(base=6.0)
    fig = plt.figure(figsize=(1.36, 0.90))
    ax = fig.add_axes([0.04, 0.30, 0.90, 0.66])
    for y, (x, lab) in enumerate(((steps(a.one), "One core"), (steps(a.busy), "All four cores busy"))):
        m, q, mx = np.median(x), np.quantile(x, 0.99), x.max()
        ax.barh(y, m, height=0.34, color=st.C_LOUPE, lw=0, zorder=2)
        ax.plot([q, q], [y - 0.17, y + 0.17], color=st.INK, lw=0.7, zorder=3)
        ax.plot(mx, y, marker="^", ms=2.6, color=st.INK, mec="none", zorder=3)
        ax.text(mx + 16, y, f"{m:.0f} ms, max. {mx:.0f} ms", va="center", ha="left", fontsize=5.6)
        ax.text(3, y - 0.24, lab, va="bottom", ha="left", fontsize=5.6)
    ax.axvline(500, color=st.INK3, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.text(494, -0.24, "Next step", ha="right", va="bottom", fontsize=5.6, color=st.INK2)
    ax.set_ylim(1.30, -0.66)
    ax.set_xlim(0, 505)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 250, 500])
    ax.set_xlabel("Time after the step starts (ms)", labelpad=1.0)
    ax.get_xticklabels()[0].set_ha("left")
    ax.get_xticklabels()[-1].set_ha("right")
    st.save(fig, "fig5_onboard_timing", dpi=600)


if __name__ == "__main__":
    main()
