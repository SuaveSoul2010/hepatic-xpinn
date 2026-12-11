from __future__ import annotations

import argparse
import math

import gmsh

import config

TAG_DOMAIN_PV = 1
TAG_DOMAIN_HA = 2
TAG_DOMAIN_SIN = 3
TAG_DOMAIN_CV = 4

# where the taper hands over to the straight run
SPLINE_HANDOVER_X = 250.0


def fillet_geometry():
    r = config.WALL_FILLET_R
    R, cx = config.CV_R, config.CV_CENTER_X
    if r <= 0.0:
        return config.OSTIUM_Y, None, None, config.OSTIUM_X, config.OSTIUM_Y
    # approach height so the arc lands on the ostium
    centre_y = config.OSTIUM_Y * (R - r) / R
    approach_height = centre_y + r
    centre_x = cx - math.sqrt((R - r) ** 2 - centre_y ** 2)
    return approach_height, centre_x, centre_y, centre_x, config.OSTIUM_Y


def build():
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("Hepatic_Lobule_YJunction")
    geo = gmsh.model.geo

    lc_coarse, lc_fine = config.MESH_LC_COARSE, config.MESH_LC_FINE
    pv_top = config.PORTAL_Y + config.PORTAL_D / 2
    pv_bot = config.PORTAL_Y - config.PORTAL_D / 2
    ha_top = config.ARTERY_Y + config.ARTERY_D / 2
    ha_bot = config.ARTERY_Y - config.ARTERY_D / 2
    jx0, jx1 = config.JUNC_START_X, config.JUNC_END_X
    throat = config.SIN_BED_D / 2
    cvx, cvr = config.CV_CENTER_X, config.CV_R
    height, fcx, fcy, wall_x, ostium_y = fillet_geometry()

    def point(x, y, lc):
        return geo.addPoint(x, y, 0.0, lc)

    # Portal venule and hepatic arteriole channels
    p_pv_in_bot = point(config.X0, pv_bot, lc_coarse)
    p_pv_in_top = point(config.X0, pv_top, lc_coarse)
    p_pv_int_top = point(jx0, pv_top, lc_fine)
    p_pv_int_bot = point(jx0, pv_bot, lc_fine)
    p_ha_in_bot = point(config.X0, ha_bot, lc_coarse)
    p_ha_in_top = point(config.X0, ha_top, lc_coarse)
    p_ha_int_top = point(jx0, ha_top, lc_fine)
    p_ha_int_bot = point(jx0, ha_bot, lc_fine)
    p_wedge = point(jx0 + config.JUNC_WEDGE_DX, 0.0, lc_fine)

    # Sinusoid walls
    p_throat_top = point(jx1, throat, lc_fine)
    p_throat_bot = point(jx1, -throat, lc_fine)
    p_hand_top = point(SPLINE_HANDOVER_X, height, lc_fine)
    p_hand_bot = point(SPLINE_HANDOVER_X, -height, lc_fine)
    p_tan_top = point(wall_x, height, lc_fine)
    p_tan_bot = point(wall_x, -height, lc_fine)
    p_ostium_top = point(config.OSTIUM_X, ostium_y, lc_fine)
    p_ostium_bot = point(config.OSTIUM_X, -ostium_y, lc_fine)

    # Central vein
    p_cv_center = point(cvx, config.CV_CENTER_Y, lc_coarse)
    p_cv_top = point(cvx, cvr, lc_coarse)
    p_cv_bot = point(cvx, -cvr, lc_coarse)
    p_cv_right = point(cvx + cvr, 0.0, lc_coarse)

    l_pv_inlet = geo.addLine(p_pv_in_bot, p_pv_in_top)
    l_pv_top_wall = geo.addLine(p_pv_in_top, p_pv_int_top)
    l_pv_sin_interface = geo.addLine(p_pv_int_top, p_pv_int_bot)
    l_pv_bot_wall = geo.addLine(p_pv_int_bot, p_pv_in_bot)

    l_ha_inlet = geo.addLine(p_ha_in_bot, p_ha_in_top)
    l_ha_top_wall = geo.addLine(p_ha_in_top, p_ha_int_top)
    l_ha_sin_interface = geo.addLine(p_ha_int_top, p_ha_int_bot)
    l_ha_bot_wall = geo.addLine(p_ha_int_bot, p_ha_in_bot)

    c_taper_top = geo.addSpline([p_pv_int_top, p_throat_top, p_hand_top])
    l_run_top = geo.addLine(p_hand_top, p_tan_top)
    c_taper_bot = geo.addSpline([p_hand_bot, p_throat_bot, p_ha_int_bot])
    l_run_bot = geo.addLine(p_tan_bot, p_hand_bot)
    c_wedge = geo.addBSpline([p_ha_int_top, p_wedge, p_pv_int_bot])

    if config.WALL_FILLET_R > 0.0:
        p_fillet_top = point(fcx, fcy, lc_fine)
        p_fillet_bot = point(fcx, -fcy, lc_fine)
        c_fillet_top = geo.addCircleArc(p_tan_top, p_fillet_top, p_ostium_top)
        c_fillet_bot = geo.addCircleArc(p_ostium_bot, p_fillet_bot, p_tan_bot)
        sinusoid_top = [c_taper_top, l_run_top, c_fillet_top]
        sinusoid_bot = [c_fillet_bot, l_run_bot, c_taper_bot]
    else:
        sinusoid_top = [c_taper_top, l_run_top]
        sinusoid_bot = [l_run_bot, c_taper_bot]

    l_sin_cv_interface = geo.addLine(p_ostium_top, p_ostium_bot)
    c_cv_top_wall = geo.addCircleArc(p_ostium_top, p_cv_center, p_cv_top)
    c_cv_outlet_top = geo.addCircleArc(p_cv_top, p_cv_center, p_cv_right)
    c_cv_outlet_bot = geo.addCircleArc(p_cv_right, p_cv_center, p_cv_bot)
    c_cv_bot_wall = geo.addCircleArc(p_cv_bot, p_cv_center, p_ostium_bot)

    surf_pv = geo.addPlaneSurface([geo.addCurveLoop(
        [l_pv_inlet, l_pv_top_wall, l_pv_sin_interface, l_pv_bot_wall])])
    surf_ha = geo.addPlaneSurface([geo.addCurveLoop(
        [l_ha_inlet, l_ha_top_wall, l_ha_sin_interface, l_ha_bot_wall])])
    surf_sin = geo.addPlaneSurface([geo.addCurveLoop(
        sinusoid_top + [l_sin_cv_interface] + sinusoid_bot
        + [-l_ha_sin_interface, c_wedge, -l_pv_sin_interface])])
    surf_cv = geo.addPlaneSurface([geo.addCurveLoop(
        [c_cv_top_wall, c_cv_outlet_top, c_cv_outlet_bot, c_cv_bot_wall,
         -l_sin_cv_interface])])

    geo.synchronize()

    gmsh.model.addPhysicalGroup(2, [surf_pv], tag=TAG_DOMAIN_PV, name="Domain_PortalVenule")
    gmsh.model.addPhysicalGroup(2, [surf_ha], tag=TAG_DOMAIN_HA, name="Domain_HepaticArteriole")
    gmsh.model.addPhysicalGroup(2, [surf_sin], tag=TAG_DOMAIN_SIN, name="Domain_Sinusoid")
    gmsh.model.addPhysicalGroup(2, [surf_cv], tag=TAG_DOMAIN_CV, name="Domain_CentralVein")

    gmsh.model.addPhysicalGroup(1, [l_pv_inlet], tag=config.TAG_FACET_PV,
                                name="Inlet_PortalVenule")
    gmsh.model.addPhysicalGroup(1, [l_ha_inlet], tag=config.TAG_FACET_HA,
                                name="Inlet_HepaticArteriole")
    gmsh.model.addPhysicalGroup(1, [c_cv_outlet_top, c_cv_outlet_bot],
                                tag=config.TAG_FACET_CV, name="Outlet_CentralVein")
    gmsh.model.addPhysicalGroup(
        1,
        [l_pv_top_wall, l_pv_bot_wall, l_ha_top_wall, l_ha_bot_wall, c_wedge,
         c_cv_top_wall, c_cv_bot_wall] + sinusoid_top + sinusoid_bot,
        tag=config.TAG_FACET_WALL, name="NoSlip_Walls")
    gmsh.model.addPhysicalGroup(1, [l_pv_sin_interface],
                                tag=config.TAG_INTERFACE_PV_SIN, name="Interface_PV_Sinusoid")
    gmsh.model.addPhysicalGroup(1, [l_ha_sin_interface],
                                tag=config.TAG_INTERFACE_HA_SIN, name="Interface_HA_Sinusoid")
    gmsh.model.addPhysicalGroup(1, [l_sin_cv_interface],
                                tag=config.TAG_INTERFACE_SIN_CV, name="Interface_Sinusoid_CV")

    # grade toward the sinusoid walls to resolve the Brinkman layer
    gmsh.model.mesh.field.add("Distance", 1)
    gmsh.model.mesh.field.setNumbers(
        1, "CurvesList", [abs(c) for c in sinusoid_top + sinusoid_bot])
    gmsh.model.mesh.field.setNumber(1, "Sampling", 600)
    gmsh.model.mesh.field.add("Threshold", 2)
    gmsh.model.mesh.field.setNumber(2, "InField", 1)
    gmsh.model.mesh.field.setNumber(2, "SizeMin", config.MESH_LC_SINUSOID_WALL)
    gmsh.model.mesh.field.setNumber(2, "SizeMax", lc_coarse)
    gmsh.model.mesh.field.setNumber(2, "DistMin", config.SIN_D / 2.0)
    gmsh.model.mesh.field.setNumber(2, "DistMax", config.SIN_BED_D / 2.0)
    gmsh.model.mesh.field.setAsBackgroundMesh(2)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)

    gmsh.model.mesh.generate(2)
    config.MESH_DIR.mkdir(parents=True, exist_ok=True)
    gmsh.write(str(config.MSH_PATH))
    gmsh.write(str(config.MESH_VTK_PATH))

    areas = {"portal": gmsh.model.occ.getMass(2, surf_pv) if False else None}
    n_nodes = len(gmsh.model.mesh.getNodes()[0])
    surfaces = {"portal": surf_pv, "artery": surf_ha, "sinusoid": surf_sin, "central": surf_cv}
    return surfaces, n_nodes


def plot():
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import meshio

    mesh = meshio.read(str(config.MSH_PATH))
    points = mesh.points[:, :2]
    triangles = np.vstack([block.data for block in mesh.cells if block.type == "triangle"])
    tags = np.concatenate([data for key, data in mesh.cell_data.items()
                           if key == "gmsh:physical"][0][
        [i for i, block in enumerate(mesh.cells) if block.type == "triangle"][0]:][:1]) \
        if False else mesh.get_cell_data("gmsh:physical", "triangle")

    figure, axis = plt.subplots(figsize=(13, 4))
    names = {1: "portal venule", 2: "hepatic arteriole", 3: "sinusoid", 4: "central vein"}
    colours = {1: "#4C78A8", 2: "#E45756", 3: "#54A24B", 4: "#B279A2"}
    for tag, label in names.items():
        selection = triangles[tags == tag]
        if len(selection):
            axis.tripcolor(points[:, 0], points[:, 1], selection,
                           facecolors=np.zeros(len(selection)),
                           cmap=matplotlib.colors.ListedColormap([colours[tag]]),
                           edgecolors="none")
            axis.plot([], [], "s", color=colours[tag], label=f"{tag}: {label}")
    axis.set_aspect("equal")
    axis.set_xlabel("x (µm)")
    axis.set_ylabel("y (µm)")
    axis.legend(loc="upper center", ncol=4, fontsize=8)
    axis.set_title(f"Y-junction lobule, fillet r = {config.WALL_FILLET_R} µm")
    path = config.MESH_DIR / "hepatic_lobule_yjunction.png"
    figure.savefig(path, dpi=170, bbox_inches="tight")
    print(f"Plot written to: {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    height, fcx, fcy, wall_x, ostium_y = fillet_geometry()
    surfaces, n_nodes = build()
    print(f"Mesh written to: {config.MSH_PATH}")
    print(f"  nodes: {n_nodes}")
    print(f"  fillet radius:        {config.WALL_FILLET_R} µm")
    print(f"  wall approach height: {height:.4f} µm (config OSTIUM_Y = {config.OSTIUM_Y:.4f})")
    print(f"  ostium point:         ({config.OSTIUM_X}, {ostium_y:.4f}) -- exactly as configured")
    gmsh.finalize()
    if args.plot:
        plot()
