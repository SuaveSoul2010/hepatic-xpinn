from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import config
import figure_io
import figstyle
import lobule_gmsh

FIGURE_DIR = config.FIGURE_DIR
# pale so dimension lines stay legible
REGIONS = {
    config.TAG_CELL_PV_BRANCH: ("portal vein branch", "#BBD0E8"),
    config.TAG_CELL_HA_BRANCH: ("hepatic artery branch", "#F5C4C2"),
    config.TAG_CELL_SINUSOID: ("sinusoidal bed", "#C3E0BC"),
    config.TAG_CELL_CV: ("central vein", "#E2C9DF"),
    config.TAG_CELL_PV_TRUNK: ("portal vein trunk", "#8FA9C4"),
    config.TAG_CELL_HA_TRUNK: ("hepatic artery trunk", "#D79B98"),
}
INK, GUIDE = "#1B2430", "#7A8595"
MESH_LINES = MESH_LINE_TAGS = None


def lobule_context(plt, matplotlib, points, triangles, tags, out, formats):
    import numpy as np
    centre = np.array([config.CV_CENTER_X, 0.0])
    trunk_r, branch_x0 = lobule_gmsh.layout()
    radius = config.CV_CENTER_X - branch_x0

    wall = np.vstack([b.data for b in MESH_LINES if b.type == "line"])
    wall_tags = MESH_LINE_TAGS
    segments = points[wall[wall_tags == config.TAG_FACET_WALL]]

    figstyle.use_style()
    figure, axis = figstyle.figure("text", 0.94)

    def rotate(xy, degrees):
        angle = np.radians(degrees)
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        return (xy - centre) @ rotation.T + centre

    # the other five sectors are drawn as outlines
    from matplotlib.collections import LineCollection
    for turn in range(1, 6):
        # rasterized to keep the SVG small
        axis.add_collection(LineCollection(
            rotate(segments.reshape(-1, 2), 60 * turn).reshape(-1, 2, 2),
            colors="#B9C0CB", linewidths=0.5, zorder=2, rasterized=True))
        vertex = rotate(np.array([[branch_x0, 0.0]]), 60 * turn)[0]
        axis.plot(*vertex, marker="o", ms=7, mfc="#DCE2EA", mec="#7A8595", mew=0.9,
                  zorder=4)

    for tag, (_, colour) in REGIONS.items():
        selection = triangles[tags == tag]
        if len(selection):
            axis.tripcolor(points[:, 0], points[:, 1], selection,
                           facecolors=np.zeros(len(selection)),
                           cmap=matplotlib.colors.ListedColormap([colour]),
                           edgecolors="none", zorder=3, rasterized=True)

    hexagon = np.array([[centre[0] + radius * np.cos(np.radians(180 + 60 * k)),
                         radius * np.sin(np.radians(180 + 60 * k))] for k in range(7)])
    axis.plot(hexagon[:, 0], hexagon[:, 1], color=INK, lw=1.2, ls=(0, (7, 5)), zorder=5)
    axis.add_patch(plt.Circle(centre, config.CV_R, facecolor=REGIONS[config.TAG_CELL_CV][1],
                              edgecolor=INK, lw=0.9, zorder=6))
    axis.plot(*(branch_x0, 0.0), marker="o", ms=8, mfc="white", mec=INK, mew=1.2, zorder=7)

    # keep clear of the hexagon edge
    axis.annotate("modelled domain\none triad-to-vein path",
                  xy=(215, 9), xytext=(250, 372), fontsize=figstyle.BASE_PT, weight="bold",
                  color=INK, ha="center", va="center",
                  arrowprops=dict(arrowstyle="-", color=GUIDE, lw=0.9))
    axis.annotate(f"portal triad\n(PV + HA, $\\varnothing${2 * trunk_r:.0f} µm each)",
                  xy=(branch_x0, 0), xytext=(-150, -150), fontsize=figstyle.ANNOTATION_PT, color=INK,
                  ha="center", va="center",
                  arrowprops=dict(arrowstyle="-", color=GUIDE, lw=0.9))
    axis.annotate(f"central vein  $\\varnothing${config.CENTRAL_D:.0f} µm",
                  xy=(centre[0], config.CV_R), xytext=(centre[0] + 60, 150),
                  fontsize=figstyle.ANNOTATION_PT, color=INK, ha="center", va="center",
                  arrowprops=dict(arrowstyle="-", color=GUIDE, lw=0.9))
    # radius dimension outside the domain
    for x, y0 in ((branch_x0, 0.0), (centre[0], -config.CV_R)):
        axis.plot([x, x], [y0, -62], color=GUIDE, lw=0.6, ls=(0, (4, 3)), zorder=5)
    axis.annotate("", xy=(branch_x0, -62), xytext=(centre[0], -62),
                  arrowprops=dict(arrowstyle="<->", color=INK, lw=1.1), zorder=6)
    axis.text(0.5 * (branch_x0 + centre[0]), -58,
              f"centroportal distance  {radius:.1f} µm", ha="center", va="bottom",
              fontsize=figstyle.ANNOTATION_PT, color=INK, zorder=8)
    # the model is a channel along one radius, not a filled 60-degree wedge
    axis.text(centre[0], -radius - 55,
              "the model resolves one portal-triad-to-vein path (outlines: the other five).\n"
              "A full sector is 60° of bed, so the walls bounding this channel stand in\n"
              "for symmetry planes between neighbouring paths.",
              ha="center", va="top", fontsize=figstyle.ANNOTATION_PT, color=figstyle.MUTED)

    axis.set_aspect("equal")
    axis.set_xlabel("x (µm)")
    axis.set_ylabel("y (µm)")
    axis.set_title("Hepatic lobule: the modelled domain in context", pad=12)
    span = radius * 1.22
    axis.set_xlim(centre[0] - span, centre[0] + span)
    axis.set_ylim(-span - 100, span)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.text(0.995, -0.09, f"geometry {config.provenance()['geometry_sha256'][:12]}",
              transform=axis.transAxes, ha="right", va="top", fontsize=figstyle.MICRO_PT, color=GUIDE)
    for path in figure_io.save(figure, out, formats):
        print(f"Lobule context written to: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path,
                        default=FIGURE_DIR / "hepatic_lobule_circulation.png")
    parser.add_argument("--lobule-out", type=Path,
                        default=FIGURE_DIR / "hexagonal_hepatic_lobule.png")
    parser.add_argument("--only", choices=("domain", "lobule"))
    # rasterize mesh fills, keep labels as text
    parser.add_argument("--formats", nargs="+", default=list(figure_io.FORMATS))
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import meshio

    mesh = meshio.read(str(config.MSH_PATH))
    points = mesh.points[:, :2]
    triangles = np.vstack([b.data for b in mesh.cells if b.type == "triangle"])
    tags = mesh.get_cell_data("gmsh:physical", "triangle")
    global MESH_LINES, MESH_LINE_TAGS
    MESH_LINES = mesh.cells
    MESH_LINE_TAGS = mesh.get_cell_data("gmsh:physical", "line")

    trunk_r, branch_x0 = lobule_gmsh.layout()
    throat, _, _, throat_x = lobule_gmsh.fillet_geometry()
    junction_half = config.PORTAL_Y + config.PORTAL_D / 2.0
    pv_bot = config.PORTAL_Y - config.PORTAL_D / 2.0

    figstyle.use_style()
    figure, axis = figstyle.figure("text", 0.52)
    for tag, (_, colour) in REGIONS.items():
        selection = triangles[tags == tag]
        if len(selection):
            axis.tripcolor(points[:, 0], points[:, 1], selection,
                           facecolors=np.zeros(len(selection)),
                           cmap=matplotlib.colors.ListedColormap([colour]),
                           edgecolors="none", rasterized=True)

    def extension(x, y0, y1):
        axis.plot([x, x], [y0, y1], color=GUIDE, lw=0.6, ls=(0, (4, 3)), zorder=3)

    def extension_h(y, x0, x1):
        axis.plot([x0, x1], [y, y], color=GUIDE, lw=0.6, ls=(0, (4, 3)), zorder=3)

    def dim_h(y, x0, x1, text, from_y=None, size=figstyle.ANNOTATION_PT):
        if from_y is not None:
            extension(x0, from_y, y)
            extension(x1, from_y, y)
        axis.annotate("", xy=(x0, y), xytext=(x1, y),
                      arrowprops=dict(arrowstyle="<->", color=INK, lw=1.0,
                                      shrinkA=0, shrinkB=0), zorder=4)
        axis.text(0.5 * (x0 + x1), y + 1.6, text, ha="center", va="bottom",
                  fontsize=size, color=INK, zorder=5)

    def dim_v(x, y0, y1, text, from_x=None, offset=-4.5, size=figstyle.ANNOTATION_PT):
        if from_x is not None:
            extension_h(y0, from_x, x)
            extension_h(y1, from_x, x)
        axis.annotate("", xy=(x, y0), xytext=(x, y1),
                      arrowprops=dict(arrowstyle="<->", color=INK, lw=1.0,
                                      shrinkA=0, shrinkB=0), zorder=4)
        axis.text(x + offset, 0.5 * (y0 + y1), text, rotation=90, ha="center",
                  va="center", fontsize=size, color=INK, zorder=5)

    def label(text, xy, xytext, size=figstyle.ANNOTATION_PT, weight="normal"):
        axis.annotate(text, xy=xy, xytext=xytext, fontsize=size, color=INK,
                      weight=weight, ha="center", va="center", zorder=5,
                      arrowprops=dict(arrowstyle="-", color=GUIDE, lw=0.8,
                                      shrinkA=3, shrinkB=3))

    # Horizontal dimensions
    dim_h(-44, branch_x0, config.JUNC_START_X,
          f"terminal branch  {config.BRANCH_L:.0f}", from_y=config.ARTERY_Y)
    dim_h(-57, config.JUNC_START_X, config.OSTIUM_X,
          f"sinusoidal bed  {config.OSTIUM_X - config.JUNC_START_X:.0f}")
    dim_h(-70, branch_x0, config.CV_CENTER_X,
          f"centroportal distance  {config.CV_CENTER_X - branch_x0:.1f} µm")

    # Vertical dimensions (the center offset goes in the trunk label)
    dim_v(-28, pv_bot, config.PORTAL_Y + config.PORTAL_D / 2,
          f"$\\varnothing${config.PORTAL_D:.0f}", from_x=branch_x0 - trunk_r, offset=-5.5)
    # arrow on the junction, text clear of the septum
    axis.annotate("", xy=(config.JUNC_START_X + 3, -junction_half),
                  xytext=(config.JUNC_START_X + 3, junction_half),
                  arrowprops=dict(arrowstyle="<->", color=INK, lw=1.0,
                                  shrinkA=0, shrinkB=0), zorder=4)
    label(f"bed inlet  {2 * junction_half:.0f} µm",
          (config.JUNC_START_X + 3, junction_half), (78, 39))
    # horizontal, since the bed is only ~21 um tall here
    axis.annotate("", xy=(throat_x - 15, -throat), xytext=(throat_x - 15, throat),
                  arrowprops=dict(arrowstyle="<->", color=INK, lw=1.0,
                                  shrinkA=0, shrinkB=0), zorder=4)
    extension_h(throat, throat_x, throat_x - 15)
    extension_h(-throat, throat_x, throat_x - 15)
    axis.text(throat_x - 30, -throat - 6.0, f"throat {2 * throat:.1f}", ha="center",
              va="top", fontsize=figstyle.ANNOTATION_PT, color=INK, zorder=5)
    dim_v(config.CV_CENTER_X + config.CV_R + 11, -config.CV_R, config.CV_R,
          f"$\\varnothing${config.CENTRAL_D:.0f}", from_x=config.CV_CENTER_X, offset=5.5)

    # Named features
    label(f"axial trunk cross-sections\n$\\varnothing${2 * trunk_r:.0f} µm, "
          f"centres $y=\\pm${config.PORTAL_Y:.0f} µm",
          (branch_x0 - trunk_r * 0.6, config.PORTAL_Y + trunk_r * 0.6), (2, 52))
    label("Y-junction: branches merge\ninto the bed at "
          f"$x={config.JUNC_START_X:.0f}$ µm", (config.JUNC_START_X + 7, 0), (118, -36))
    # stay above the bed dimension arrow at y = -44
    label(f"ostium  {2 * config.OSTIUM_Y:.1f} µm\nat $x={config.OSTIUM_X:.0f}$ µm",
          (config.OSTIUM_X, -config.OSTIUM_Y), (274, -36))
    label(f"fillet $r={config.WALL_FILLET_R:.0f}$ µm\n(blends bed wall into the vein)",
          (throat_x + 1, throat + 0.6), (322, 50))
    label("bed tapers monotonically\nfrom the branch span to the throat",
          (185, 15.5), (158, 50))
    # below the vein, between the two dimension arrows
    label(f"central vein, $x={config.CV_CENTER_X:.1f}$ µm",
          (config.CV_CENTER_X, -config.CV_R), (352, -46))

    axis.axhline(0, color=GUIDE, lw=0.6, ls=(0, (6, 4)), zorder=2)

    axis.set_title("Hepatic lobule: computational domain and dimensions  (µm)",
                   pad=12)
    axis.set_xlabel("x (µm)")
    axis.set_ylabel("y (µm)")
    axis.set_aspect("equal")
    axis.set_xlim(-50, 412)
    axis.set_ylim(-82, 62)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    handles = [plt.Line2D([], [], marker="s", ls="", ms=9, color=colour,
                          label=f"{tag}: {name}")
               for tag, (name, colour) in sorted(REGIONS.items())]
    axis.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.52),
                ncol=3, frameon=False, columnspacing=1.4,
                handletextpad=0.5)
    axis.text(0.995, -0.52, f"geometry {config.provenance()['geometry_sha256'][:12]}",
              transform=axis.transAxes, ha="right", va="bottom",
              fontsize=figstyle.MICRO_PT, color=GUIDE)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.only != "lobule":
        for path in figure_io.save(figure, args.out, args.formats):
            print(f"Domain drawing written to: {path}")
    plt.close(figure)
    if args.only != "domain":
        lobule_context(plt, matplotlib, points, triangles, tags, args.lobule_out,
                       args.formats)


if __name__ == "__main__":
    main()
