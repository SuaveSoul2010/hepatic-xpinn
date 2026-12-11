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

DOMAIN_TAGS = {"portal": 1, "artery": 2, "sinusoid": 3, "central": 4}
INTERFACE_TAGS = {
    "portal_sinusoid": config.TAG_INTERFACE_PV_SIN,
    "artery_sinusoid": config.TAG_INTERFACE_HA_SIN,
    "sinusoid_central": config.TAG_INTERFACE_SIN_CV,
}
BOUNDARY_TAGS = {
    "portal_inlet": config.TAG_FACET_PV,
    "artery_inlet": config.TAG_FACET_HA,
    "central_outlet": config.TAG_FACET_CV,
    "wall": config.TAG_FACET_WALL,
}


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
    return (corners[chosen, 0]
            + r1[:, None] * edge1[chosen]
            + r2[:, None] * edge2[chosen])


def sample_lines(points, connectivity, count, rng):
    ends = points[connectivity]
    direction = ends[:, 1] - ends[:, 0]
    lengths = np.linalg.norm(direction, axis=1)
    chosen = rng.choice(len(connectivity), size=count, p=lengths / lengths.sum())
    t = rng.random(count)
    return ends[chosen, 0] + t[:, None] * direction[chosen]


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
        "geometry": "y_junction",
        "mesh": config.MSH_PATH.name,
        "coordinate_unit": "um",
        "steady": True,
        "columns": ["x", "y"],
        "sampled_from": "mesh cell and facet tags",
        "seed": seed,
        "domains": {}, "interfaces": {}, "boundaries": {},
    }

    def emit(group, name, tag, count, kind):
        if kind == "triangle":
            selection = triangles[triangle_tags == tag]
            sampler, connectivity = sample_triangles, selection
        else:
            selection = lines[line_tags == tag]
            sampler, connectivity = sample_lines, selection
        if not len(selection):
            raise RuntimeError(f"No {kind} elements tagged {tag} for {group}/{name}")
        sampled = sampler(points, connectivity, count, rng)
        filename = (f"collocation_{name}.npy" if group == "domains"
                    else f"{group}_{name}.npy")
        np.save(output_dir / filename, sampled)
        manifest[group][name] = {"file": filename, "n_points": int(count),
                                 "tag": int(tag), "n_elements": int(len(selection))}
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


def plot(manifest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(13, 4))
    for group in ("domains", "interfaces", "boundaries"):
        for name, info in manifest[group].items():
            data = np.load(config.COLLOCATION_DIR / info["file"])
            axis.scatter(data[:, 0], data[:, 1], s=1.0, label=f"{group}/{name}")
    axis.set_aspect("equal")
    axis.set_xlabel("x (µm)")
    axis.set_ylabel("y (µm)")
    axis.legend(markerscale=8, fontsize=6, ncol=4, loc="upper center")
    path = config.COLLOCATION_DIR / "collocation_yjunction.png"
    figure.savefig(path, dpi=170, bbox_inches="tight")
    print(f"Plot written to: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    print(f"Sampling collocation points from {config.MSH_PATH.name}")
    manifest = build()
    if args.plot:
        plot(manifest)
