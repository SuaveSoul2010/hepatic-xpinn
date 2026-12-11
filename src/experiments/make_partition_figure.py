# figures/results/partition_ablation: the three domain partitions that were compared

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import meshio
import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "CFD" / "synthetic"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle, figure_io
from decomposition_ablation import Partition, fluid_segments, X_IN, X_OUT

MESH = ROOT / "data/meshes/hepatic_lobule_multisurface_lcx1.5.msh"
NPZ = ROOT / "data/dataset/hepatic_xpinn_grad03.npz"
FIG = ROOT / "figures" / "results"

# mesh physical tag -> XPINN subdomain (1 artery, 2 portal, 3 bed, 4 central vein)
PHYS = {1: 2, 5: 2, 2: 1, 6: 1, 3: 3, 4: 4}
NET_COLOR = {1: figstyle.DOMAIN["artery"], 2: figstyle.DOMAIN["portal"],
             3: figstyle.DOMAIN["sinusoid"], 4: figstyle.DOMAIN["central"]}
NET_NAME = {1: "HA net", 2: "PV net", 3: "bed net", 4: "CV net"}
TINT = 0.25                        # mix with white so the large fills stay light


def tint(hex_color):
    rgb = np.array(matplotlib.colors.to_rgb(hex_color))
    return tuple(rgb + (1.0 - rgb) * TINT)


def cut_lines(part, wall, iface):
    if part.kind == "shift" and part.delta == 0:
        segs = []
        for name, xc in (("artery_sinusoid", X_IN), ("portal_sinusoid", X_IN), ("sinusoid_central", X_OUT)):
            y = iface[name][:, 1]
            segs.append([(xc, y.min()), (xc, y.max())])
        return segs
    segs = [[(xc, lo), (xc, hi)] for xc in part.cuts for lo, hi in fluid_segments(wall, xc)]
    if part.kind == "shift":
        # the HA/PV septum wedge runs into the bed; the y = 0 line starts at its tip
        near = wall[(np.abs(wall[:, 1]) < 1.0) & (wall[:, 0] < X_IN + 30)]
        segs.append([(float(near[:, 0].max()), 0.0), (part.x_in, 0.0)])
    return segs


def boundary_loops(tri):
    edges = Counter(tuple(sorted(e)) for t in tri for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])))
    nbr = {}
    for (a, b), n in edges.items():
        if n == 1:
            nbr.setdefault(a, []).append(b); nbr.setdefault(b, []).append(a)
    loops, seen = [], set()
    for start in nbr:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [v for v in nbr[cur] if v != prev]
            if not nxt or nxt[0] == start:
                break
            prev, cur = cur, nxt[0]
            if cur in seen:
                break
            loop.append(cur); seen.add(cur)
        loops.append(loop)
    return loops


def loops_path(pts, loops):
    verts, codes = [], []
    for lp in loops:
        verts += [pts[i] for i in lp] + [pts[lp[0]]]
        codes += [MPath.MOVETO] + [MPath.LINETO] * (len(lp) - 1) + [MPath.CLOSEPOLY]
    return MPath(verts, codes)


def main():
    m = meshio.read(str(MESH))
    pts = m.points[:, :2]
    tri = np.vstack([b.data for b in m.cells if b.type == "triangle"])
    tags = m.get_cell_data("gmsh:physical", "triangle")
    phys = np.vectorize(PHYS.get)(tags)
    cen = pts[tri].mean(axis=1)

    data = np.load(NPZ, allow_pickle=True)["data"].item()
    wall = np.asarray(data["boundaries"]["wall"]["xy"])
    allx = np.concatenate([np.asarray(data["domains"][n]["xy"])[:, 0]
                           for n in ("artery", "portal", "sinusoid", "central")])
    xr = (float(allx.min()), float(allx.max()))
    iface = {k: np.asarray(v["xy"]) for k, v in data["interfaces"].items()}
    parts = [
        (Partition("shift", 0.0, wall_xy=wall),
         r"(a) Physical interfaces (XPINN): $k$ error 4.8%"),
        (Partition("shift", 40.0, wall_xy=wall),
         r"(b) Shifted cuts, $\delta = 40\,\mu$m: $k$ error 72%"),
        (Partition("strips", wall_xy=wall, x_range=xr),
         r"(c) Equal-width strips: $k$ error 60%"),
    ]

    figstyle.use_style()
    matplotlib.rcParams["hatch.linewidth"] = 0.5
    fig, axes = figstyle.figure("column", 1.0, nrows=3)
    bed_path = loops_path(pts, boundary_loops(tri[phys == 3]))
    fluid_path = loops_path(pts, boundary_loops(tri))

    for ax, (part, title) in zip(axes, parts):
        owner = part.cell_of(cen)
        ax.tripcolor(pts[:, 0], pts[:, 1], tri, facecolors=owner.astype(float),
                     cmap=matplotlib.colors.ListedColormap([tint(NET_COLOR[n]) for n in (1, 2, 3, 4)]),
                     vmin=0.5, vmax=4.5, edgecolors="face", lw=0.3, antialiased=True, rasterized=True)
        # hatching marks the Brinkman-Darcy bed, which is the same in every panel
        ax.add_patch(PathPatch(bed_path, facecolor="none", edgecolor="none", lw=0,
                               hatch="//////", hatchcolor=(1, 1, 1, 0.75)))
        ax.add_patch(PathPatch(fluid_path, facecolor="none", edgecolor=figstyle.INK, lw=0.6))
        ax.add_collection(LineCollection(cut_lines(part, wall, iface), colors=figstyle.INK,
                                         linewidths=1.6, capstyle="butt"))
        if part.kind == "strips":
            # strips have no physical meaning, so just number them
            labels = [("net 1", (12, 18)), ("net 1", (12, -18)), ("net 2", (130, 0)),
                      ("net 3", (232, 0)), ("net 4", (347.5, 0))]
        else:
            labels = [(NET_NAME[1], (12, -18)), (NET_NAME[2], (12, 18)),
                      (NET_NAME[3], (195, 0)), (NET_NAME[4], (347.5, 0))]
        for text, (x, y) in labels:
            ax.text(x, y, text, ha="center", va="center", fontsize=figstyle.ANNOTATION_PT,
                    color=figstyle.INK, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        if part.kind == "shift" and part.delta > 0:
            for x0, x1 in ((50.0, part.x_in), (part.x_out, 312.0)):
                ax.annotate("", xy=(x1, 41), xytext=(x0, 41),
                            arrowprops=dict(arrowstyle="<->", lw=0.8, color=figstyle.INK,
                                            shrinkA=0, shrinkB=0))
                ax.text((x0 + x1) / 2, 44, r"$\delta$", ha="center", va="bottom",
                        fontsize=figstyle.ANNOTATION_PT)
        ax.set_title(title, loc="left")
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_xlim(-24, 387); ax.set_ylim(-39, 56)

    a = axes[0]
    a.plot([330, 380], [-46, -46], color=figstyle.INK, lw=1.2, clip_on=False)
    a.text(355, -49, r"50 $\mu$m", ha="center", va="top", fontsize=figstyle.ANNOTATION_PT)
    handles = [Patch(facecolor="#e3e7ec", edgecolor="none", label="Navier–Stokes"),
               Patch(facecolor="#e3e7ec", edgecolor="none", hatch="//////", hatchcolor="white",
                     label="Brinkman–Darcy"),
               Line2D([], [], color=figstyle.INK, lw=1.6, label="network boundary")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False,
               columnspacing=0.8, handlelength=1.2, handletextpad=0.4)

    for w in figure_io.save(fig, FIG / "partition_ablation"):
        print("  written:", w.relative_to(ROOT))


if __name__ == "__main__":
    main()
