from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_SYNTHETIC_DIR = Path(__file__).resolve().parent / "synthetic"
if str(_SYNTHETIC_DIR) not in sys.path:
    sys.path.insert(0, str(_SYNTHETIC_DIR))

import config

# a subdomain can span several mesh regions, so sample them weighted by area
DOMAIN_TAGS = {name: tags for name, tags in config.XPINN_SUBDOMAINS.items()}
INTERFACE_TAGS = {
    "portal_sinusoid": (config.TAG_INTERFACE_PV_SIN,),
    "artery_sinusoid": (config.TAG_INTERFACE_HA_SIN,),
    "sinusoid_central": (config.TAG_INTERFACE_SIN_CV,),
    "portal_trunk": (config.TAG_INTERFACE_PV_TRUNK,),
    "artery_trunk": (config.TAG_INTERFACE_HA_TRUNK,),
}
BOUNDARY_TAGS = {"wall": (config.TAG_FACET_WALL,)}


def read_mesh():
    import meshio
    mesh = meshio.read(str(config.MSH_PATH))
    points = mesh.points[:, :2]
    cells = {}
    for kind in ("triangle", "line"):
        blocks = [block.data for block in mesh.cells if block.type == kind]
        if blocks:
            cells[kind] = (np.vstack(blocks),
                           np.asarray(mesh.get_cell_data("gmsh:physical", kind)))
    return points, cells


def sample_triangles(points, connectivity, count, rng):
    corners = points[connectivity]
    edge1 = corners[:, 1] - corners[:, 0]
    edge2 = corners[:, 2] - corners[:, 0]
    areas = 0.5 * np.abs(edge1[:, 0] * edge2[:, 1] - edge1[:, 1] * edge2[:, 0])
    chosen = rng.choice(len(connectivity), size=count, p=areas / areas.sum())
    r1, r2 = rng.random(count), rng.random(count)
    # reflect the unit square into the triangle
    flip = r1 + r2 > 1.0
    r1[flip], r2[flip] = 1.0 - r1[flip], 1.0 - r2[flip]
    points = (corners[chosen, 0]
              + r1[:, None] * edge1[chosen]
              + r2[:, None] * edge2[chosen])
    return points, chosen


def sample_lines(points, connectivity, count, rng):
    ends = points[connectivity]
    direction = ends[:, 1] - ends[:, 0]
    lengths = np.linalg.norm(direction, axis=1)
    chosen = rng.choice(len(connectivity), size=count, p=lengths / lengths.sum())
    t = rng.random(count)
    return ends[chosen, 0] + t[:, None] * direction[chosen], chosen


def build(seed=None):
    seed = config.COLLOCATION_SEED if seed is None else seed
    rng = np.random.default_rng(seed)
    points, cells = read_mesh()
    if "triangle" not in cells or "line" not in cells:
        raise RuntimeError(f"{config.MSH_PATH} has no tagged triangles or lines")
    triangles, triangle_tags = cells["triangle"]
    lines, line_tags = cells["line"]

    output_dir = config.COLLOCATION_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "geometry": "top_down_lobule",
            "coordinate_unit": "um",
        "steady": True,
        "columns": ["x", "y"],
        "sampled_from": "mesh cell and facet tags",
        "seed": seed,
        "provenance": config.provenance(),
        "domains": {}, "interfaces": {}, "boundaries": {},
    }

    def emit(group, name, tags, count, kind):
        mask = np.isin(triangle_tags if kind == "triangle" else line_tags, tags)
        if kind == "triangle":
            selection, element_tags = triangles[mask], triangle_tags[mask]
            sampler = sample_triangles
        else:
            selection, element_tags = lines[mask], line_tags[mask]
            sampler = sample_lines
        if not len(selection):
            raise RuntimeError(f"No {kind} elements tagged {tags} for {group}/{name}")
        sampled, chosen = sampler(points, selection, count, rng)
        # record the tag now, since locating it later misplaces points near shared edges
        point_tags = element_tags[chosen].astype(np.int32)
        filename = (f"collocation_{name}.npy" if group == "domains"
                    else f"{group}_{name}.npy")
        np.save(output_dir / filename, sampled)
        tag_filename = filename.replace(".npy", "_tags.npy")
        np.save(output_dir / tag_filename, point_tags)
        manifest[group][name] = {"file": filename, "tag_file": tag_filename,
                                 "n_points": int(count),
                                 "tags": [int(t) for t in tags],
                                 "n_elements": int(len(selection))}
        print(f"  {group:11s} {name:18s} {count:6d} points from "
              f"{len(selection):7d} {kind}s -> {filename}")

    for name, count in config.COLLOCATION_POINTS["domains"].items():
        emit("domains", name, DOMAIN_TAGS[name], count, "triangle")
    for name, count in config.COLLOCATION_POINTS["interfaces"].items():
        emit("interfaces", name, INTERFACE_TAGS[name], count, "line")
    for name, count in config.COLLOCATION_POINTS["boundaries"].items():
        emit("boundaries", name, BOUNDARY_TAGS[name], count, "line")

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


REGION_STYLE = {
    config.TAG_CELL_PV_BRANCH: ("portal venule", "#4C78A8"),
    config.TAG_CELL_HA_BRANCH: ("hepatic arteriole", "#E45756"),
    config.TAG_CELL_SINUSOID: ("sinusoidal bed", "#54A24B"),
    config.TAG_CELL_CV: ("central vein  (sink)", "#B279A2"),
    config.TAG_CELL_PV_TRUNK: ("PV trunk  (source)", "#1B3A5C"),
    config.TAG_CELL_HA_TRUNK: ("HA trunk  (source)", "#8B1A18"),
}
FACET_STYLE = {
    "interfaces/portal_sinusoid": ("portal | sinusoid", "#2C6FBB", "o"),
    "interfaces/artery_sinusoid": ("artery | sinusoid", "#C0392B", "o"),
    "interfaces/sinusoid_central": ("sinusoid | central", "#7D3C98", "o"),
    "interfaces/portal_trunk": ("PV trunk chord", "#16A085", "s"),
    "interfaces/artery_trunk": ("HA trunk chord", "#B7950B", "s"),
    "boundaries/wall": ("wall  (no-slip)", "#2C3E50", "."),
}


def plot(manifest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figure_io

    domain_xy, domain_tags = [], []
    for name, info in manifest["domains"].items():
        domain_xy.append(np.load(config.COLLOCATION_DIR / info["file"]))
        domain_tags.append(np.load(config.COLLOCATION_DIR / info["tag_file"]))
    domain_xy = np.vstack(domain_xy)
    domain_tags = np.concatenate(domain_tags)

    import figstyle
    figstyle.use_style()
    figure, axes = figstyle.figure("text", 0.51, nrows=2, sharex=True, sharey=True)

    for tag, (label, colour) in REGION_STYLE.items():
        sel = domain_tags == tag
        if sel.any():
            axes[0].scatter(domain_xy[sel, 0], domain_xy[sel, 1], s=1.6, c=colour,
                            label=f"{label}  ({int(sel.sum())})", rasterized=True)
    axes[0].set_title(
        f"domain points, coloured by mesh region: {len(domain_xy)} points, "
        f"usable_for_pde_residual = True",
        pad=8)

    # faint backdrop so the facet points read against the geometry
    axes[1].scatter(domain_xy[:, 0], domain_xy[:, 1], s=0.6, c="#DDE1E7",
                    rasterized=True, zorder=1)
    total = 0
    for group in ("interfaces", "boundaries"):
        for name, info in manifest[group].items():
            key = f"{group}/{name}"
            label, colour, marker = FACET_STYLE.get(key, (name, "#444444", "o"))
            data = np.load(config.COLLOCATION_DIR / info["file"])
            total += len(data)
            axes[1].scatter(data[:, 0], data[:, 1], s=11 if marker != "." else 5,
                            c=colour, marker=marker, linewidths=0,
                            label=f"{label}  ({len(data)})", rasterized=True, zorder=3)
    axes[1].set_title(
        f"interface and boundary points: {total} points, "
        f"usable_for_pde_residual = False (data and continuity only)",
        pad=8)

    for axis, scale, drop in zip(axes, (6, 1.6), (-0.12, -0.42)):
        axis.set_aspect("equal")
        axis.set_ylabel("y (µm)")
        axis.legend(markerscale=scale, ncol=3, loc="upper center",
                    bbox_to_anchor=(0.5, drop), frameon=False, columnspacing=1.2,
                    handletextpad=0.3)
    axes[1].set_xlabel("x (µm)")
    figure.suptitle("XPINN collocation points, sampled from the tagged mesh")
    for written in figure_io.save(figure, config.FIGURE_DIR / "collocation_points.png"):
        print(f"Plot written to: {written}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    print(f"Sampling collocation points from {config.MSH_PATH.name}")
    manifest = build()
    if args.plot:
        plot(manifest)
