from __future__ import annotations

import argparse
import textwrap
import math

import gmsh

import config

SPLINE_HANDOVER_X = 250.0


def layout():
    trunk_r = config.PORTAL_D / 2.0
    # branch from the trunk to the junction
    branch_x0 = config.JUNC_START_X - config.BRANCH_L
    return trunk_r, branch_x0


def fillet_geometry():
    # fillet between the sinusoid wall and the vein

    r = config.WALL_FILLET_R
    R, cx = config.CV_R, config.CV_CENTER_X
    if r <= 0.0:
        return config.OSTIUM_Y, None, None, config.OSTIUM_X
    # fillet center sits R + r along the outward radial
    ux = (config.OSTIUM_X - cx) / R
    uy = config.OSTIUM_Y / R
    centre_x = cx + (R + r) * ux
    centre_y = (R + r) * uy
    approach_height = centre_y - r
    return approach_height, centre_x, centre_y, centre_x


def build():
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("Hepatic_Lobule_TopDown")
    geo = gmsh.model.geo

    lc_coarse, lc_fine = config.MESH_LC_COARSE, config.MESH_LC_FINE
    pv_top = config.PORTAL_Y + config.PORTAL_D / 2
    pv_bot = config.PORTAL_Y - config.PORTAL_D / 2
    ha_top = config.ARTERY_Y + config.ARTERY_D / 2
    ha_bot = config.ARTERY_Y - config.ARTERY_D / 2
    jx0, jx1 = config.JUNC_START_X, config.JUNC_END_X
    cvx, cvr = config.CV_CENTER_X, config.CV_R
    trunk_r, branch_x0 = layout()
    height, fcx, fcy, wall_x = fillet_geometry()

    def point(x, y, lc):
        return geo.addPoint(x, y, 0.0, lc)

    # trunk cross-sections
    def trunk(centre_y, top_y, bottom_y):
        # right half of the circle is the branch interface

        centre = point(branch_x0, centre_y, lc_fine)
        cap_top = point(branch_x0, top_y, lc_fine)
        cap_bot = point(branch_x0, bottom_y, lc_fine)
        outer = point(branch_x0 - trunk_r, centre_y, lc_fine)
        inner = point(branch_x0 + trunk_r, centre_y, lc_fine)
        wall = [geo.addCircleArc(cap_top, centre, outer),
                geo.addCircleArc(outer, centre, cap_bot)]
        interface = [geo.addCircleArc(cap_bot, centre, inner),
                     geo.addCircleArc(inner, centre, cap_top)]
        return cap_top, cap_bot, wall, interface

    pv_cap_top, pv_cap_bot, pv_arcs, pv_iface = trunk(config.PORTAL_Y, pv_top, pv_bot)
    ha_cap_top, ha_cap_bot, ha_arcs, ha_iface = trunk(config.ARTERY_Y, ha_top, ha_bot)

    p_pv_int_top = point(jx0, pv_top, lc_fine)
    p_pv_int_bot = point(jx0, pv_bot, lc_fine)
    p_ha_int_top = point(jx0, ha_top, lc_fine)
    p_ha_int_bot = point(jx0, ha_bot, lc_fine)
    p_wedge = point(jx0 + config.JUNC_WEDGE_DX, 0.0, lc_fine)

    # keeps the taper monotone
    taper_y = pv_top + (height - pv_top) * (jx1 - jx0) / (SPLINE_HANDOVER_X - jx0)
    p_throat_top = point(jx1, taper_y, lc_fine)
    p_throat_bot = point(jx1, -taper_y, lc_fine)
    p_hand_top = point(SPLINE_HANDOVER_X, height, lc_fine)
    p_hand_bot = point(SPLINE_HANDOVER_X, -height, lc_fine)
    if config.WALL_FILLET_R > 0.0:
        p_tan_top = point(wall_x, height, lc_fine)
        p_tan_bot = point(wall_x, -height, lc_fine)
    p_ostium_top = point(config.OSTIUM_X, config.OSTIUM_Y, lc_fine)
    p_ostium_bot = point(config.OSTIUM_X, -config.OSTIUM_Y, lc_fine)
    if config.WALL_FILLET_R <= 0.0:
        # with no fillet these points coincide, and gmsh rejects duplicates
        p_tan_top, p_tan_bot = p_ostium_top, p_ostium_bot

    p_cv_center = point(cvx, config.CV_CENTER_Y, lc_coarse)
    p_cv_top = point(cvx, cvr, lc_coarse)
    p_cv_bot = point(cvx, -cvr, lc_coarse)
    p_cv_right = point(cvx + cvr, 0.0, lc_coarse)

    l_pv_top_wall = geo.addLine(pv_cap_top, p_pv_int_top)
    l_pv_bot_wall = geo.addLine(p_pv_int_bot, pv_cap_bot)
    l_pv_sin_interface = geo.addLine(p_pv_int_top, p_pv_int_bot)
    l_ha_top_wall = geo.addLine(ha_cap_top, p_ha_int_top)
    l_ha_bot_wall = geo.addLine(p_ha_int_bot, ha_cap_bot)
    l_ha_sin_interface = geo.addLine(p_ha_int_top, p_ha_int_bot)

    c_taper_top = geo.addSpline([p_pv_int_top, p_throat_top, p_hand_top])
    l_run_top = geo.addLine(p_hand_top, p_tan_top)
    c_taper_bot = geo.addSpline([p_hand_bot, p_throat_bot, p_ha_int_bot])
    l_run_bot = geo.addLine(p_tan_bot, p_hand_bot)
    c_wedge = geo.addSpline([p_ha_int_top, p_wedge, p_pv_int_bot])

    if config.WALL_FILLET_R > 0.0:
        p_fillet_top = point(fcx, fcy, lc_fine)
        p_fillet_bot = point(fcx, -fcy, lc_fine)
        sinusoid_top = [c_taper_top, l_run_top,
                        geo.addCircleArc(p_tan_top, p_fillet_top, p_ostium_top)]
        sinusoid_bot = [geo.addCircleArc(p_ostium_bot, p_fillet_bot, p_tan_bot),
                        l_run_bot, c_taper_bot]
    else:
        sinusoid_top = [c_taper_top, l_run_top]
        sinusoid_bot = [l_run_bot, c_taper_bot]

    l_sin_cv_interface = geo.addLine(p_ostium_top, p_ostium_bot)
    # the whole central vein is wall, blood leaves axially
    cv_arcs = [geo.addCircleArc(p_ostium_top, p_cv_center, p_cv_top),
               geo.addCircleArc(p_cv_top, p_cv_center, p_cv_right),
               geo.addCircleArc(p_cv_right, p_cv_center, p_cv_bot),
               geo.addCircleArc(p_cv_bot, p_cv_center, p_ostium_bot)]

    surf_pv_trunk = geo.addPlaneSurface([geo.addCurveLoop(pv_arcs + pv_iface)])
    surf_ha_trunk = geo.addPlaneSurface([geo.addCurveLoop(ha_arcs + ha_iface)])
    surf_pv = geo.addPlaneSurface([geo.addCurveLoop(
        [l_pv_top_wall, l_pv_sin_interface, l_pv_bot_wall] + pv_iface)])
    surf_ha = geo.addPlaneSurface([geo.addCurveLoop(
        [l_ha_top_wall, l_ha_sin_interface, l_ha_bot_wall] + ha_iface)])
    surf_sin = geo.addPlaneSurface([geo.addCurveLoop(
        sinusoid_top + [l_sin_cv_interface] + sinusoid_bot
        + [-l_ha_sin_interface, c_wedge, -l_pv_sin_interface])])
    surf_cv = geo.addPlaneSurface([geo.addCurveLoop(cv_arcs + [-l_sin_cv_interface])])

    geo.synchronize()

    gmsh.model.addPhysicalGroup(2, [surf_pv], tag=config.TAG_CELL_PV_BRANCH,
                                name="Domain_PortalVenule")
    gmsh.model.addPhysicalGroup(2, [surf_ha], tag=config.TAG_CELL_HA_BRANCH,
                                name="Domain_HepaticArteriole")
    gmsh.model.addPhysicalGroup(2, [surf_sin], tag=config.TAG_CELL_SINUSOID,
                                name="Domain_Sinusoid")
    gmsh.model.addPhysicalGroup(2, [surf_cv], tag=config.TAG_CELL_CV,
                                name="Domain_CentralVein")
    gmsh.model.addPhysicalGroup(2, [surf_pv_trunk], tag=config.TAG_CELL_PV_TRUNK,
                                name="Trunk_PortalVein")
    gmsh.model.addPhysicalGroup(2, [surf_ha_trunk], tag=config.TAG_CELL_HA_TRUNK,
                                name="Trunk_HepaticArtery")

    gmsh.model.addPhysicalGroup(
        1,
        [l_pv_top_wall, l_pv_bot_wall, l_ha_top_wall, l_ha_bot_wall, c_wedge]
        + pv_arcs + ha_arcs + cv_arcs + sinusoid_top + sinusoid_bot,
        tag=config.TAG_FACET_WALL, name="NoSlip_Walls")
    gmsh.model.addPhysicalGroup(1, [l_pv_sin_interface],
                                tag=config.TAG_INTERFACE_PV_SIN, name="Interface_PV_Sinusoid")
    gmsh.model.addPhysicalGroup(1, [l_ha_sin_interface],
                                tag=config.TAG_INTERFACE_HA_SIN, name="Interface_HA_Sinusoid")
    gmsh.model.addPhysicalGroup(1, [l_sin_cv_interface],
                                tag=config.TAG_INTERFACE_SIN_CV, name="Interface_Sinusoid_CV")
    gmsh.model.addPhysicalGroup(1, pv_iface, tag=config.TAG_INTERFACE_PV_TRUNK,
                                name="Interface_PVTrunk_Venule")
    gmsh.model.addPhysicalGroup(1, ha_iface, tag=config.TAG_INTERFACE_HA_TRUNK,
                                name="Interface_HATrunk_Arteriole")

    gmsh.model.mesh.field.add("Distance", 1)
    gmsh.model.mesh.field.setNumbers(
        1, "CurvesList", [abs(c) for c in sinusoid_top + sinusoid_bot])
    gmsh.model.mesh.field.setNumber(1, "Sampling", 600)
    gmsh.model.mesh.field.add("Threshold", 2)
    gmsh.model.mesh.field.setNumber(2, "InField", 1)
    gmsh.model.mesh.field.setNumber(2, "SizeMin", config.MESH_LC_SINUSOID_WALL)
    gmsh.model.mesh.field.setNumber(2, "SizeMax", lc_coarse)
    gmsh.model.mesh.field.setNumber(2, "DistMin", config.SIN_D / 2.0)
    gmsh.model.mesh.field.setNumber(2, "DistMax", pv_top)
    # extra grading at the septum tip and where the source jumps
    gmsh.model.mesh.field.add("Distance", 3)
    gmsh.model.mesh.field.setNumbers(
        3, "CurvesList", [c_wedge, l_sin_cv_interface] + pv_iface + ha_iface)
    gmsh.model.mesh.field.setNumber(3, "Sampling", 400)
    gmsh.model.mesh.field.add("Threshold", 4)
    gmsh.model.mesh.field.setNumber(4, "InField", 3)
    gmsh.model.mesh.field.setNumber(4, "SizeMin", config.MESH_LC_SOURCE_EDGE)
    gmsh.model.mesh.field.setNumber(4, "SizeMax", lc_coarse)
    gmsh.model.mesh.field.setNumber(4, "DistMin", trunk_r / 4.0)
    gmsh.model.mesh.field.setNumber(4, "DistMax", trunk_r * 2.0)
    gmsh.model.mesh.field.add("Min", 5)
    gmsh.model.mesh.field.setNumbers(5, "FieldsList", [2, 4])
    gmsh.model.mesh.field.setAsBackgroundMesh(5)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)

    gmsh.model.mesh.generate(2)
    config.MESH_DIR.mkdir(parents=True, exist_ok=True)
    gmsh.write(str(config.MSH_PATH))
    gmsh.write(str(config.MESH_VTK_PATH))
    n_nodes = len(gmsh.model.mesh.getNodes()[0])
    gmsh.finalize()
    return n_nodes, branch_x0, trunk_r


def plot():
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import meshio

    mesh = meshio.read(str(config.MSH_PATH))
    points = mesh.points[:, :2]
    triangles = np.vstack([b.data for b in mesh.cells if b.type == "triangle"])
    tags = mesh.get_cell_data("gmsh:physical", "triangle")
    names = {1: "portal vein branch", 2: "hepatic artery branch", 3: "sinusoidal bed",
             4: "central vein (sink)", 5: "portal vein trunk (source)", 6: "hepatic artery trunk (source)"}
    colours = {1: "#4C78A8", 2: "#E45756", 3: "#54A24B",
               4: "#B279A2", 5: "#1B3A5C", 6: "#8B1A18"}
    import figstyle
    figstyle.use_style()
    figure, axis = figstyle.figure("column", 0.61)

    for tag, label in names.items():
        selection = triangles[tags == tag]
        if len(selection):
            axis.tripcolor(points[:, 0], points[:, 1], selection,
                           facecolors=np.zeros(len(selection)),
                           cmap=matplotlib.colors.ListedColormap([colours[tag]]),
                           edgecolors="none", rasterized=True)
            axis.plot([], [], "s", color=colours[tag], label=f"{tag}: {label}")
    axis.set_aspect("equal")
    axis.set_xlabel("x (µm)")
    axis.set_ylabel("y (µm)")

    figure.legend(*axis.get_legend_handles_labels(), loc="outside lower center",
                  ncol=2, frameon=False, columnspacing=0.8, handletextpad=0.4)
    axis.set_title("\n".join(textwrap.wrap(
        "Top-down lobule: axial trunks, Y-junction, sinusoidal bed", 40)))
    import figure_io
    for written in figure_io.save(figure, config.FIGURE_DIR / "hepatic_lobule_topdown.png"):
        print(f"Plot written to: {written}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    n_nodes, branch_x0, trunk_r = build()
    print(f"Mesh written to: {config.MSH_PATH}")
    print(f"  nodes: {n_nodes}")
    print(f"  trunk cross-sections at x = {branch_x0:.1f} µm, radius {trunk_r:.1f} µm")
    print(f"  branch length {config.BRANCH_L} µm -> junction at x = {config.JUNC_START_X}")
    print(f"  bed tapers {2 * (config.PORTAL_Y + config.PORTAL_D / 2):.1f} µm at the "
          f"junction to {2 * config.OSTIUM_Y:.1f} µm at the ostium "
          f"({config.OSTIUM_X}, {config.OSTIUM_Y:.3f}); CV centre x = {config.CV_CENTER_X}")
    if args.plot:
        plot()
