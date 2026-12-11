from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# Page geometry
COLUMN_WIDTH_IN = 3.25
TEXT_WIDTH_IN = 6.75

# Type
BASE_PT = 9.5
TICK_PT = BASE_PT - 1.0        # 8.5
LEGEND_PT = BASE_PT - 1.0      # 8.5
ANNOTATION_PT = BASE_PT - 1.0  # 8.5, in-axes callouts
MICRO_PT = BASE_PT - 2.5       # 7.0, provenance hashes and corner stamps

# Color
INK = "#1B3A5C"        # primary text and strong strokes
GUIDE = "#8A94A6"      # dimension lines, secondary annotation
HAIRLINE = "#DDE1E7"   # grids, faint separators
MUTED = "#5A6472"      # captions inside axes

DOMAIN = {              # the four subdomains, used across schematics
    "portal": "#4C78A8",
    "artery": "#C0392B",
    "sinusoid": "#54A24B",
    "central": "#7D3C98",
}
SERIES = ["#4C78A8", "#C0392B", "#54A24B", "#B279A2", "#E45756", "#2C6FBB"]


def use_style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman",
                       "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",

        "font.size": BASE_PT,
        "axes.labelsize": BASE_PT,
        "axes.titlesize": BASE_PT,
        "xtick.labelsize": TICK_PT,
        "ytick.labelsize": TICK_PT,
        "legend.fontsize": LEGEND_PT,
        "figure.titlesize": BASE_PT + 1.0,

        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GUIDE,
        "axes.linewidth": 0.8,
        "axes.prop_cycle": mpl.cycler(color=SERIES),

        "axes.grid": True,
        "grid.color": HAIRLINE,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,

        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.columnspacing": 1.2,

        "lines.linewidth": 1.4,
        "lines.markersize": 4.0,

        "figure.constrained_layout.use": True,
        "savefig.bbox": None,
        "savefig.pad_inches": 0.0,
        "savefig.transparent": False,
        "figure.dpi": 170,
    })


def figure(width="column", aspect=0.62, nrows=1, ncols=1, **kwargs):
    inches = {"column": COLUMN_WIDTH_IN, "text": TEXT_WIDTH_IN}.get(width, width)
    return plt.subplots(nrows, ncols, figsize=(inches, inches * aspect),
                        layout="constrained", **kwargs)


def annotate(axis, text, xy, **kwargs):
    kwargs.setdefault("fontsize", ANNOTATION_PT)
    kwargs.setdefault("color", INK)
    return axis.annotate(text, xy=xy, **kwargs)


def stamp(figure_, text):
    figure_.text(0.995, 0.005, text, ha="right", va="bottom",
                 fontsize=MICRO_PT, color=GUIDE)
