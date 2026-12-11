from __future__ import annotations

import math

import gmsh

import config

TAG_DOMAIN_PV = 1
TAG_DOMAIN_HA = 2
TAG_DOMAIN_SIN = 3
TAG_DOMAIN_CV = 4


def build():
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("Hepatic_Lobule_Slice")
    occ = gmsh.model.occ

    length = config.SLICE_DOMAIN_L
    height = config.SLICE_DOMAIN_H
    vessels = {
        "pv": (config.SLICE_PV_CENTER, config.SLICE_PV_D / 2.0, TAG_DOMAIN_PV),
        "ha": (config.SLICE_HA_CENTER, config.SLICE_HA_D / 2.0, TAG_DOMAIN_HA),
        "cv": (config.SLICE_CV_CENTER, config.SLICE_CV_D / 2.0, TAG_DOMAIN_CV),
    }

    for name, ((cx, cy), radius, _) in vessels.items():
        if not (radius < cx < length - radius):
            raise ValueError(f"{name} disc leaves the domain in x")
        if abs(cy) + radius >= height / 2.0:
            raise ValueError(f"{name} disc leaves the domain in y")
    names = list(vessels)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            (x1, y1), r1, _ = vessels[first]
            (x2, y2), r2, _ = vessels[second]
            if math.hypot(x1 - x2, y1 - y2) <= r1 + r2:
                raise ValueError(f"{first} and {second} discs overlap")

    rectangle = occ.addRectangle(0.0, -height / 2.0, 0.0, length, height)
    discs = {name: occ.addDisk(cx, cy, 0.0, radius, radius)
             for name, ((cx, cy), radius, _) in vessels.items()}

    # fragmenting keeps the vessel/bed interfaces shared
    fragments, _ = occ.fragment([(2, rectangle)], [(2, tag) for tag in discs.values()])
    occ.synchronize()

    surfaces = [tag for dim, tag in fragments if dim == 2]
    if len(surfaces) != 4:
        raise RuntimeError(f"Expected 4 surfaces after fragmenting, got {len(surfaces)}")

    # identify fragments by centroid, the leftover is the bed
    assignment = {}
    for name, ((cx, cy), radius, _) in vessels.items():
        best = min(surfaces, key=lambda tag: math.dist(occ.getCenterOfMass(2, tag)[:2], (cx, cy)))
        if math.dist(occ.getCenterOfMass(2, best)[:2], (cx, cy)) > 0.1 * radius:
            raise RuntimeError(f"Could not identify the {name} disc among the fragments")
        assignment[name] = best
    remaining = [tag for tag in surfaces if tag not in assignment.values()]
    if len(remaining) != 1:
        raise RuntimeError("Could not identify a unique sinusoid surface")
    assignment["sinusoid"] = remaining[0]

    def boundary_curves(surface_tag):
        return [abs(tag) for dim, tag in
                gmsh.model.getBoundary([(2, surface_tag)], oriented=False) if dim == 1]

    interfaces = {name: boundary_curves(assignment[name]) for name in vessels}
    bed_curves = boundary_curves(assignment["sinusoid"])
    vessel_curves = {curve for curves in interfaces.values() for curve in curves}
    outer_wall = [curve for curve in bed_curves if curve not in vessel_curves]
    if not outer_wall:
        raise RuntimeError("No outer boundary curves found")

    gmsh.model.addPhysicalGroup(2, [assignment["pv"]], tag=TAG_DOMAIN_PV, name="Domain_PortalVenule")
    gmsh.model.addPhysicalGroup(2, [assignment["ha"]], tag=TAG_DOMAIN_HA, name="Domain_HepaticArteriole")
    gmsh.model.addPhysicalGroup(2, [assignment["sinusoid"]], tag=TAG_DOMAIN_SIN, name="Domain_Sinusoid")
    gmsh.model.addPhysicalGroup(2, [assignment["cv"]], tag=TAG_DOMAIN_CV, name="Domain_CentralVein")

    gmsh.model.addPhysicalGroup(1, interfaces["pv"], tag=config.TAG_INTERFACE_PV_SIN,
                                name="Interface_PV_Sinusoid")
    gmsh.model.addPhysicalGroup(1, interfaces["ha"], tag=config.TAG_INTERFACE_HA_SIN,
                                name="Interface_HA_Sinusoid")
    gmsh.model.addPhysicalGroup(1, interfaces["cv"], tag=config.TAG_INTERFACE_SIN_CV,
                                name="Interface_Sinusoid_CV")
    gmsh.model.addPhysicalGroup(1, outer_wall, tag=config.TAG_FACET_WALL, name="Slice_Boundary")

    # refine toward the vessel walls
    gmsh.model.mesh.field.add("Distance", 1)
    gmsh.model.mesh.field.setNumbers(1, "CurvesList", sorted(vessel_curves))
    gmsh.model.mesh.field.setNumber(1, "Sampling", 400)
    gmsh.model.mesh.field.add("Threshold", 2)
    gmsh.model.mesh.field.setNumber(2, "InField", 1)
    gmsh.model.mesh.field.setNumber(2, "SizeMin", config.SLICE_MESH_LC_FINE)
    gmsh.model.mesh.field.setNumber(2, "SizeMax", config.SLICE_MESH_LC_COARSE)
    gmsh.model.mesh.field.setNumber(2, "DistMin", config.SLICE_HA_D / 2.0)
    gmsh.model.mesh.field.setNumber(2, "DistMax", config.SLICE_CV_D)
    gmsh.model.mesh.field.setAsBackgroundMesh(2)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)

    gmsh.model.mesh.generate(2)
    config.MESH_DIR.mkdir(parents=True, exist_ok=True)
    gmsh.write(str(config.SLICE_MSH_PATH))
    gmsh.write(str(config.SLICE_MESH_VTK_PATH))

    areas = {name: gmsh.model.occ.getMass(2, tag) for name, tag in assignment.items()}
    n_nodes = len(gmsh.model.mesh.getNodes()[0])
    gmsh.finalize()
    return assignment, areas, n_nodes


if __name__ == "__main__":
    assignment, areas, n_nodes = build()
    print(f"Slice mesh written to: {config.SLICE_MSH_PATH}")
    print(f"  nodes: {n_nodes}")
    for name, area in areas.items():
        print(f"  {name:9s} area = {area:10.2f} um^2")
    total = sum(areas.values())
    print(f"  total     area = {total:10.2f} um^2 "
          f"(rectangle = {config.SLICE_DOMAIN_L * config.SLICE_DOMAIN_H:.2f})")
