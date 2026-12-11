from __future__ import annotations

import gmsh

import config

gmsh.initialize()
gmsh.model.add("Hepatic_Lobule_MultiSurface")

lc_coarse = config.MESH_LC_COARSE
lc_fine = config.MESH_LC_FINE

portal_d = config.PORTAL_D
artery_d = config.ARTERY_D
sin_d = config.SIN_D
cv_r = config.CV_R

x0 = config.X0
junc_start_x = config.JUNC_START_X
junc_end_x = config.JUNC_END_X
ostium_x = config.OSTIUM_X
ostium_y = config.OSTIUM_Y
cv_center_x = config.CV_CENTER_X
portal_y = config.PORTAL_Y
artery_y = config.ARTERY_Y

geo = gmsh.model.geo

# Geometry points
p_pv_in_bot = geo.addPoint(x0, portal_y - portal_d / 2, 0, lc_coarse)
p_pv_in_top = geo.addPoint(x0, portal_y + portal_d / 2, 0, lc_coarse)
p_pv_int_top = geo.addPoint(junc_start_x, portal_y + portal_d / 2, 0, lc_fine)
p_pv_int_bot = geo.addPoint(junc_start_x, portal_y - portal_d / 2, 0, lc_fine)

p_ha_in_bot = geo.addPoint(x0, artery_y - artery_d / 2, 0, lc_coarse)
p_ha_in_top = geo.addPoint(x0, artery_y + artery_d / 2, 0, lc_coarse)
p_ha_int_top = geo.addPoint(junc_start_x, artery_y + artery_d / 2, 0, lc_fine)
p_ha_int_bot = geo.addPoint(junc_start_x, artery_y - artery_d / 2, 0, lc_fine)

p_junc_wedge = geo.addPoint(junc_start_x + config.JUNC_WEDGE_DX, 0.0, 0, lc_fine)
p_sin_top_mid = geo.addPoint(junc_end_x, sin_d / 2, 0, lc_fine)
p_sin_bot_mid = geo.addPoint(junc_end_x, -sin_d / 2, 0, lc_fine)

p_ostium_top = geo.addPoint(ostium_x, ostium_y, 0, lc_fine)
p_ostium_bot = geo.addPoint(ostium_x, -ostium_y, 0, lc_fine)

p_cv_center = geo.addPoint(cv_center_x, 0.0, 0, lc_coarse)
p_cv_top = geo.addPoint(cv_center_x, cv_r, 0, lc_coarse)
p_cv_bot = geo.addPoint(cv_center_x, -cv_r, 0, lc_coarse)
p_cv_right = geo.addPoint(cv_center_x + cv_r, 0.0, 0, lc_coarse)

# Curves
l_pv_inlet = geo.addLine(p_pv_in_bot, p_pv_in_top)
l_pv_top_wall = geo.addLine(p_pv_in_top, p_pv_int_top)
l_pv_sin_interface = geo.addLine(p_pv_int_top, p_pv_int_bot)
l_pv_bot_wall = geo.addLine(p_pv_int_bot, p_pv_in_bot)

l_ha_inlet = geo.addLine(p_ha_in_bot, p_ha_in_top)
l_ha_top_wall = geo.addLine(p_ha_in_top, p_ha_int_top)
l_ha_sin_interface = geo.addLine(p_ha_int_top, p_ha_int_bot)
l_ha_bot_wall = geo.addLine(p_ha_int_bot, p_ha_in_bot)

c_sin_top_wall = geo.addBSpline([p_pv_int_top, p_sin_top_mid, p_ostium_top])
l_sin_cv_interface = geo.addLine(p_ostium_top, p_ostium_bot)
c_sin_bot_wall = geo.addBSpline([p_ostium_bot, p_sin_bot_mid, p_ha_int_bot])
c_inner_wedge = geo.addBSpline([p_ha_int_top, p_junc_wedge, p_pv_int_bot])

c_cv_top_wall = geo.addCircleArc(p_ostium_top, p_cv_center, p_cv_top)
c_cv_outlet_top = geo.addCircleArc(p_cv_top, p_cv_center, p_cv_right)
c_cv_outlet_bot = geo.addCircleArc(p_cv_right, p_cv_center, p_cv_bot)
c_cv_bot_wall = geo.addCircleArc(p_cv_bot, p_cv_center, p_ostium_bot)

# Surfaces
loop_pv = geo.addCurveLoop([l_pv_inlet, l_pv_top_wall, l_pv_sin_interface, l_pv_bot_wall])
surf_pv = geo.addPlaneSurface([loop_pv])

loop_ha = geo.addCurveLoop([l_ha_inlet, l_ha_top_wall, l_ha_sin_interface, l_ha_bot_wall])
surf_ha = geo.addPlaneSurface([loop_ha])

loop_sin = geo.addCurveLoop([
    c_sin_top_wall,
    l_sin_cv_interface,
    c_sin_bot_wall,
    -l_ha_sin_interface,
    c_inner_wedge,
    -l_pv_sin_interface,
])
surf_sin = geo.addPlaneSurface([loop_sin])

loop_cv = geo.addCurveLoop([
    c_cv_top_wall,
    c_cv_outlet_top,
    c_cv_outlet_bot,
    c_cv_bot_wall,
    -l_sin_cv_interface,
])
surf_cv = geo.addPlaneSurface([loop_cv])

geo.synchronize()

# Physical groups
gmsh.model.addPhysicalGroup(2, [surf_pv], tag=1, name="Domain_PortalVenule")
gmsh.model.addPhysicalGroup(2, [surf_ha], tag=2, name="Domain_HepaticArteriole")
gmsh.model.addPhysicalGroup(2, [surf_sin], tag=3, name="Domain_Sinusoid")
gmsh.model.addPhysicalGroup(2, [surf_cv], tag=4, name="Domain_CentralVein")

gmsh.model.addPhysicalGroup(1, [l_pv_inlet], tag=config.TAG_FACET_PV, name="Inlet_PortalVenule")
gmsh.model.addPhysicalGroup(1, [l_ha_inlet], tag=config.TAG_FACET_HA, name="Inlet_HepaticArteriole")
gmsh.model.addPhysicalGroup(
    1, [c_cv_outlet_top, c_cv_outlet_bot], tag=config.TAG_FACET_CV, name="Outlet_CentralVein"
)
gmsh.model.addPhysicalGroup(
    1,
    [
        l_pv_top_wall, l_pv_bot_wall,
        l_ha_top_wall, l_ha_bot_wall,
        c_sin_top_wall, c_sin_bot_wall, c_inner_wedge,
        c_cv_top_wall, c_cv_bot_wall,
    ],
    tag=config.TAG_FACET_WALL,
    name="NoSlip_Walls",
)

gmsh.model.addPhysicalGroup(1, [l_pv_sin_interface], tag=config.TAG_INTERFACE_PV_SIN, name="Interface_PV_Sinusoid")
gmsh.model.addPhysicalGroup(1, [l_ha_sin_interface], tag=config.TAG_INTERFACE_HA_SIN, name="Interface_HA_Sinusoid")
gmsh.model.addPhysicalGroup(1, [l_sin_cv_interface], tag=config.TAG_INTERFACE_SIN_CV, name="Interface_Sinusoid_CV")

gmsh.model.mesh.generate(2)
config.MESH_DIR.mkdir(parents=True, exist_ok=True)
gmsh.write(str(config.MSH_PATH))
gmsh.write(str(config.MESH_VTK_PATH))

print(f"Multi-surface mesh generated successfully: {config.MSH_PATH}")
gmsh.finalize()
