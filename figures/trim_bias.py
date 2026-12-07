"""Fig. 3: the trim hides the slow part of the torque, and a band-limited fit removes the bias of the torque gains.

(a) roll power spectra of the measured angular acceleration and of the one predicted from the motor commands, healthy
    RflyMAD real flights (scripts/analysis/roll_spectrum.py); the gap below 0.5 Hz is the trim
(b) Eq. (3): measured raw / band-limited least-squares gain (one regressor) against the command power share above
    0.5 Hz, roll and pitch of each data source; the diagonal is Eq. (3)
(c) least-squares roll/pitch gain relative to the 0.5-8 Hz fit against the lower band edge; Raw = no high-pass
    (scripts/analysis/band_sweep.py)
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import style as st

# one colour per data source (colour-blind safe, none of the method colours)
SRC = [
    ("RflyMAD real", "#332288", "o"),
    ("PX4 SIL", "#CC6677", "s"),
    ("PX4 HIL", "#882255", "^"),
    ("DragonFly", "#DDAA33", "D"),
    ("HoverFly", "#44AA99", "v"),
]
C_MEAS, C_CMD = "#332288", "#9F94D6"
BAND = "#efefef"  # physics-loss band (0.5-8 Hz)
X0 = 0.03  # x position of "Raw" in (c)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    st.setup()
    H = 84.0
    fig = plt.figure(figsize=(st.W1 * st.MM, H * st.MM))
    a = fig.add_axes([0.145, 0.665, 0.835, 0.315])
    b = fig.add_axes([0.145, 0.135, 0.300, 0.300 * st.W1 / H])
    c = fig.add_axes([0.62, 0.135, 0.36, b.get_position().height])

    # (a) spectra
    z = np.load(os.path.join(args.results, "roll_spectrum.npz"))
    f = z["f"]
    m = (f > 0.05) & (f <= 30)
    f, tau, wd = f[m], z["tau"][m, 0], z["wdot"][m, 0]
    a.axvspan(0.5, 8, color=BAND, lw=0, zorder=0)
    lo = f <= 0.5
    a.fill_between(f[lo], wd[lo], tau[lo], color=C_MEAS, alpha=0.10, lw=0, zorder=1)
    a.loglog(f, tau, color=C_CMD, lw=1.2, zorder=3)
    a.loglog(f, wd, color=C_MEAS, lw=1.2, zorder=3)
    a.text(2.0, 0.97, "Physics-loss band", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=6.5)
    a.text(
        0.2,
        np.sqrt(np.interp(0.2, f, tau) * np.interp(0.2, f, wd)) * 0.7,
        "Trim",
        fontsize=7,
        ha="center",
        va="center",
        color=C_MEAS,
        fontweight="bold",
    )
    a.text(0.10, 40, "From commands", fontsize=6.5, ha="left", va="bottom", color="#6A5FB0")
    a.text(0.15, 2.5e-4, "Measured", fontsize=6.5, ha="left", va="top", color=C_MEAS)
    a.set_xlim(0.08, 30)
    a.set_ylim(1e-6, 1e3)
    a.set_xticks([0.1, 1, 10])
    a.set_xticklabels(["0.1", "1", "10"])
    a.set_yticks([1e-6, 1e-3, 1])
    a.minorticks_off()
    a.set_xlabel("Frequency (Hz)", labelpad=1)
    a.set_ylabel("Roll power\n(rad$^2$ s$^{-4}$ Hz$^{-1}$)", linespacing=1.0)

    R = pd.read_csv(os.path.join(args.results, "band_sweep.csv"))
    # (b) Eq. (3): measured ratio against the command power share above the trim band
    D = R[(R.lo == -2) & (R.axis != "y")]
    lim = (1e-3, 1.5)
    b.plot(lim, lim, color="#555555", lw=0.7, ls=(0, (3, 2)), zorder=1)
    b.text(
        0.05,
        0.05 / 2.6,
        "Eq. (3)",
        rotation=45,
        rotation_mode="anchor",
        ha="center",
        va="top",
        fontsize=6.5,
        color="#555555",
    )
    for name, col, mk in SRC:
        g = D[D.data == name]
        b.plot(g.pred, g.b, mk, ms=3.6, color=col, mec="white", mew=0.4, ls="none", zorder=3)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlim(lim)
    b.set_ylim(lim)
    b.minorticks_off()
    t = [0.001, 0.01, 0.1, 1]
    tl = ["0.001", "0.01", "0.1", "1"]
    b.set_xticks(t)
    b.set_xticklabels(tl)
    b.set_yticks(t)
    b.set_yticklabels(tl)
    b.set_xlabel(r"$P_d\,/\,(P_{\mathrm{T}}+P_d)$", labelpad=1.5)
    b.set_ylabel(r"$\hat{b}_{\mathrm{raw}}\,/\,\hat{b}_{\mathrm{band}}$", labelpad=1.5)

    # (c) gain against the lower band edge, relative to the 0.5-8 Hz fit, mean of roll and pitch
    ref = R[(R.lo == 0.5) & (R.hi == 8.0)].set_index(["data", "axis"]).b
    S = R[(R.lo >= 0) & (R.hi == 8.0) & (R.axis != "y")].copy()
    S["rel"] = S.b / [ref[(d, x)] for d, x in zip(S.data, S.axis)]
    c.axvspan(0.5, 4, color=BAND, lw=0, zorder=0)
    c.axhline(1, color="#555555", lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    for name, col, mk in SRC:
        g = S[S.data == name].groupby("lo").rel.mean()
        x = g.index.to_numpy()
        y = g.values
        c.plot(x[1:], y[1:], color=col, lw=1.0, zorder=2)
        c.plot([X0, x[1]], [y[0], y[1]], color=col, lw=0.8, ls=(0, (1, 1.2)), zorder=2)
        c.plot(np.r_[X0, x[1:]], y, mk, ms=2.6, color=col, mec="white", mew=0.3, ls="none", zorder=3)
    c.set_xscale("log")
    c.set_xlim(0.022, 4)
    c.set_ylim(-0.07, 1.7)
    c.minorticks_off()
    c.set_xticks([X0, 0.1, 0.5, 2])
    c.set_xticklabels(["Raw", "0.1", "0.5", "2"])
    c.set_yticks([0, 0.5, 1, 1.5])
    c.set_yticklabels(["0", "0.5", "1", "1.5"])
    # axis break between Raw and the first band edge
    xb = np.sqrt(X0 * 0.05)
    tr = c.get_xaxis_transform()
    c.add_patch(
        plt.Rectangle(
            (xb * 10**-0.05, -0.02),
            xb * (10**0.05 - 10**-0.05),
            0.04,
            color="white",
            lw=0,
            transform=tr,
            clip_on=False,
            zorder=5,
        )
    )
    for dx in (-0.05, 0.05):
        c.plot(
            [xb * 10 ** (dx - 0.025), xb * 10 ** (dx + 0.025)],
            [-0.035, 0.035],
            color=st.INK,
            lw=0.6,
            transform=tr,
            clip_on=False,
            zorder=6,
        )
    c.set_xlabel("Lower band edge (Hz)", labelpad=1.5)
    c.set_ylabel(r"$\hat{b}\,/\,\hat{b}_{\mathrm{band}}$", labelpad=1.5)

    # legend: data sources (b, c)
    h = [Line2D([], [], color=col, marker=mk, ms=3.2, mec="white", mew=0.3, lw=1.0) for _, col, mk in SRC]
    fig.legend(
        h,
        [n for n, _, _ in SRC],
        loc="center",
        ncol=5,
        bbox_to_anchor=(0.54, 0.515),
        handlelength=1.3,
        columnspacing=0.8,
        handletextpad=0.35,
        fontsize=6.5,
    )
    ya = a.get_position().y0
    yb = b.get_position().y0
    st.sublabel(fig, a.get_position().x0 + a.get_position().width / 2, ya - 0.085, "(a)")
    st.sublabel(fig, b.get_position().x0 + b.get_position().width / 2, yb - 0.085, "(b)")
    st.sublabel(fig, c.get_position().x0 + c.get_position().width / 2, yb - 0.085, "(c)")
    st.save(fig, "fig3_trim")


if __name__ == "__main__":
    main()
