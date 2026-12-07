"""Shared figure style: IEEE column widths, one sans-serif family, 5-7 pt text, Okabe-Ito colours (one colour per
method, the same in every figure), vector PDF with embedded fonts plus a 300 dpi PNG."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM = 1 / 25.4
FONT = "Liberation Sans"  # metric-compatible with Arial
W1, W2 = 88.9, 181.9  # single and double column width (mm)
INK, INK2, INK3 = "#000000", "#4d4d4d", "#8c8c8c"
C_LOUPE = "#0072B2"
C_RAW = "#E69F00"  # raw-signal head
C_PHY = "#009E73"  # physics residual
C_FAULT = "#D55E00"  # faulty rotor
FAULT_BG = "#fdeee5"  # fault period
OUT = os.environ.get(
    "LOUPE_FIGURES", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "figures")
)


def setup(base=7.0):
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [FONT, "Arial", "DejaVu Sans"],
            "font.size": base,
            "axes.labelsize": base,
            "axes.titlesize": base,
            "xtick.labelsize": base - 0.5,
            "ytick.labelsize": base - 0.5,
            "legend.fontsize": base - 0.5,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.1,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "axes.labelpad": 2.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.titlelocation": "left",
            "axes.titlepad": 3,
            "legend.frameon": False,
            "legend.handlelength": 1.2,
            "legend.handletextpad": 0.4,
            "legend.labelspacing": 0.3,
            "legend.borderaxespad": 0.2,
            "legend.columnspacing": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "figure.dpi": 150,
            "mathtext.fontset": "custom",
            "mathtext.rm": FONT,
            "mathtext.it": FONT + ":italic",
            "mathtext.bf": FONT + ":bold",
            "mathtext.sf": FONT,
        }
    )


def sublabel(fig, x, y, s):
    fig.text(x, y, s, ha="center", va="top", fontsize=7.0)


def save(fig, stem, out=OUT, dpi=300):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, stem + ".pdf"))
    fig.savefig(os.path.join(out, stem + ".png"), dpi=dpi)
    plt.close(fig)
    print("wrote", os.path.join(out, stem + ".pdf"))
