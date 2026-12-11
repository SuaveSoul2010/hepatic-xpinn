from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, PathPatch
from matplotlib.path import Path as MplPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

portal_d = config.PORTAL_D
artery_d = config.ARTERY_D
branch_L = config.BRANCH_L
sin_d = config.SIN_D
sin_L = config.SIN_L
cv_r = config.CV_R

x0 = config.X0
junc_start_x = config.JUNC_START_X
junc_end_x = config.JUNC_END_X
sin_end_x = config.SIN_END_X
cv_center_x = config.CV_CENTER_X
cv_center_y = config.CV_CENTER_Y
portal_y = config.PORTAL_Y
artery_y = config.ARTERY_Y

fig, ax = plt.subplots(figsize=(13, 6))

verts = [
    (x0, portal_y + portal_d / 2),
    (junc_start_x, portal_y + portal_d / 2),
    (junc_start_x + 15, portal_y + portal_d / 2),
    (junc_end_x, sin_d / 2),
    (sin_end_x - 15, sin_d / 2),
    (sin_end_x, sin_d / 2),
    (sin_end_x + 2, sin_d / 2 + 3.5),
    (sin_end_x + 2, -(sin_d / 2 + 3.5)),
    (sin_end_x, -sin_d / 2),
    (sin_end_x - 15, -sin_d / 2),
    (junc_end_x, -sin_d / 2),
    (junc_start_x + 15, artery_y - artery_d / 2),
    (junc_start_x, artery_y - artery_d / 2),
    (x0, artery_y - artery_d / 2),
    (x0, artery_y + artery_d / 2),
    (junc_start_x, artery_y + artery_d / 2),
    (junc_start_x + config.JUNC_WEDGE_DX, 0),
    (junc_start_x, portal_y - portal_d / 2),
    (x0, portal_y - portal_d / 2),
    (x0, portal_y + portal_d / 2),
]

codes = [
    MplPath.MOVETO,
    MplPath.LINETO,
    MplPath.CURVE3, MplPath.CURVE3,
    MplPath.LINETO,
    MplPath.CURVE3, MplPath.CURVE3,
    MplPath.LINETO,
    MplPath.CURVE3, MplPath.CURVE3,
    MplPath.LINETO,
    MplPath.CURVE3, MplPath.CURVE3,
    MplPath.LINETO,
    MplPath.LINETO,
    MplPath.LINETO,
    MplPath.CURVE3, MplPath.CURVE3,
    MplPath.LINETO,
    MplPath.CLOSEPOLY,
]

ax.add_patch(PathPatch(MplPath(verts, codes), facecolor="#e1d5e7", edgecolor="#6c5b7b", linewidth=1.6, zorder=2))

ax.plot([x0, junc_start_x], [portal_y + portal_d / 2, portal_y + portal_d / 2], color="#245a9b", linewidth=1.5)
ax.plot([x0, junc_start_x], [portal_y - portal_d / 2, portal_y - portal_d / 2], color="#245a9b", linewidth=1.5)
ax.plot([x0, junc_start_x], [artery_y + artery_d / 2, artery_y + artery_d / 2], color="#b52b2b", linewidth=1.5)
ax.plot([x0, junc_start_x], [artery_y - artery_d / 2, artery_y - artery_d / 2], color="#b52b2b", linewidth=1.5)

ax.add_patch(Circle(
    (cv_center_x, cv_center_y), cv_r,
    facecolor="#c9b3d1", edgecolor="#555555", linewidth=1.8, alpha=0.7, zorder=1,
))
ax.scatter(cv_center_x, cv_center_y, s=80, color="black", zorder=5)
ax.add_patch(Circle((cv_center_x, cv_center_y), 7.0, fill=False, edgecolor="black", linewidth=1.5, zorder=5))
ax.text(
    cv_center_x, cv_center_y - 13, "Flow Out of Page\n(z-axis, ⊙)",
    fontsize=9, fontweight="bold", ha="center", va="top", color="#4a2e58",
)

arrow_kw = dict(arrowstyle="->", linewidth=1.8, color="black")
ax.annotate("", xy=(junc_start_x, portal_y), xytext=(15, portal_y), arrowprops=arrow_kw)
ax.annotate("", xy=(junc_start_x, artery_y), xytext=(15, artery_y), arrowprops=arrow_kw)
ax.annotate(
    "",
    xy=(junc_end_x + sin_L * 0.55, 0),
    xytext=(junc_end_x + sin_L * 0.25, 0),
    arrowprops=arrow_kw,
)


def dimension_line(x1, x2, y, label):
    ax.annotate("", xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="<->", color="black", linewidth=1.2))
    ax.text((x1 + x2) / 2, y + 3, label, ha="center", fontsize=9, fontweight="bold")


dimension_line(0, branch_L, 48, f"{branch_L:.0f} µm")
dimension_line(branch_L, sin_end_x, -48, f"{sin_L:.0f} µm")
ax.text(-8, portal_y, f"~{portal_d:.0f} µm", fontsize=8, ha="right", va="center")
ax.text(-8, artery_y, f"~{artery_d:.0f} µm", fontsize=8, ha="right", va="center")
ax.text(25, portal_y + portal_d / 2 + 6, "Portal venule", color="#245a9b", fontsize=11, fontweight="bold", ha="center")
ax.text(25, artery_y - artery_d / 2 - 12, "Hepatic arteriole", color="#b52b2b", fontsize=11, fontweight="bold", ha="center")
ax.text(junc_end_x + sin_L / 2, sin_d / 2 + 8, "Sinusoidal channel", color="#69448a", fontsize=11, fontweight="bold", ha="center")
ax.text(
    cv_center_x, cv_r + 8, f"Central vein\n(Ø {config.CENTRAL_D:.0f} µm)",
    color="#69448a", fontsize=11, fontweight="bold", ha="center", va="bottom",
)

ax.set_title("Hepatic Lobule Microcirculation 2D Computational Domain", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("x (µm)", fontsize=11)
ax.set_ylabel("y (µm)", fontsize=11)
ax.set_xlim(-35, cv_center_x + cv_r + 25)
ax.set_ylim(-65, 65)
ax.set_aspect("equal")
ax.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.show()
