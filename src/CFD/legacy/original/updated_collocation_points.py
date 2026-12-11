from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats.qmc import LatinHypercube

_SYNTHETIC_DIR = Path(__file__).resolve().parent / "synthetic"
if str(_SYNTHETIC_DIR) not in sys.path:
    sys.path.insert(0, str(_SYNTHETIC_DIR))

import config

# TAG_VESSELS is [portal, artery, central]
DOMAIN_TAGS = {
    "portal": config.TAG_VESSELS[0],
    "artery": config.TAG_VESSELS[1],
    "sinusoid": config.TAG_SINUSOID,
    "central": config.TAG_VESSELS[2],
}
INTERFACE_TAGS = {
    "portal__sinusoid": config.TAG_INTERFACE_PV_SIN,
    "artery__sinusoid": config.TAG_INTERFACE_HA_SIN,
    "sinusoid__central": config.TAG_INTERFACE_SIN_CV,
}
BOUNDARY_TAGS = {
    "portal_inlet": config.TAG_FACET_PV,
    "artery_inlet": config.TAG_FACET_HA,
    "central_outlet": config.TAG_FACET_CV,
}

rand_seed = config.COLLOCATION_SEED
t_min = config.COLLOCATION_T_MIN
t_max = config.COLLOCATION_T_MAX

portal_d = config.PORTAL_D
artery_d = config.ARTERY_D
sin_d = config.SIN_D
cv_r = config.CV_R

x0 = config.X0
junc_start_x = config.JUNC_START_X
junc_end_x = config.JUNC_END_X
junc_radius_big = config.JUNC_RADIUS_BIG
junc_radius_small = config.JUNC_RADIUS_SMALL
ostium_x = config.OSTIUM_X
ostium_y = config.OSTIUM_Y

portal_y = config.PORTAL_Y
artery_y = config.ARTERY_Y
cv_center_x = config.CV_CENTER_X
cv_center_y = config.CV_CENTER_Y

POINTS = config.COLLOCATION_POINTS

results = {
    "domains": {"portal": None, "artery": None, "sinusoid": None, "central": None},
    "interfaces": {"portal_sinusoid": None, "artery_sinusoid": None, "sinusoid_central": None},
    "boundaries": {"portal": None, "artery": None, "central": None},
}

# load the mesh once
_MESH_CACHE: dict = {}


def _sample_time(points):
    points[:, 2] = t_min + points[:, 2] * (t_max - t_min)
    return points


def generate_rectangle(x_min, y_min, x_max, y_max, num_points):
    if y_min > y_max:
        y_min, y_max = y_max, y_min
    sampler = LatinHypercube(d=3, seed=rand_seed)
    points = sampler.random(n=num_points)
    points[:, 0] = points[:, 0] * (x_max - x_min) + x_min
    points[:, 1] = points[:, 1] * (y_max - y_min) + y_min
    return _sample_time(points)


def generate_circle(x, y, r, num_points):
    res = np.empty((0, 3))
    while len(res) < num_points:
        points = generate_rectangle(x - r, y - r, x + r, y + r, num_points)
        points = points[(points[:, 0] - x) ** 2 + (points[:, 1] - y) ** 2 <= r**2]
        res = np.vstack([res, points])
    return res[:num_points]


def generate_junction(x, y, r_big, r_small, num_points):
    res = np.empty((0, 3))
    while len(res) < num_points:
        points = generate_rectangle(x, y - r_big, x + r_big, y + r_big, num_points)
        dist2 = (points[:, 0] - x) ** 2 + (points[:, 1] - y) ** 2
        points = points[(dist2 <= r_big**2) & (dist2 >= r_small**2)]
        res = np.vstack([res, points])
    return res[:num_points]


def generate_line_vertical(x, y_min, y_max, num_points):
    if y_min > y_max:
        y_min, y_max = y_max, y_min
    sampler = LatinHypercube(d=3, seed=rand_seed)
    points = sampler.random(n=num_points)
    points[:, 0] = x
    points[:, 1] = points[:, 1] * (y_max - y_min) + y_min
    return _sample_time(points)


def generate_cv_outlet_arc(num_points):
    sampler = LatinHypercube(d=2, seed=rand_seed)
    raw = sampler.random(n=num_points)
    # θ in [-π/2, π/2] covers the outlet arcs
    theta = -0.5 * np.pi + raw[:, 0] * np.pi
    points = np.empty((num_points, 3))
    points[:, 0] = cv_center_x + cv_r * np.cos(theta)
    points[:, 1] = cv_center_y + cv_r * np.sin(theta)
    points[:, 2] = raw[:, 1]
    return _sample_time(points)


def _load_mesh_data():
    if _MESH_CACHE:
        return (
            _MESH_CACHE["domain"],
            _MESH_CACHE["cell_tags"],
            _MESH_CACHE["facet_tags"],
            _MESH_CACHE["tree"],
        )

    from mpi4py import MPI
    from dolfinx import geometry
    from dolfinx.io import gmsh as gmshio

    if not config.MSH_PATH.exists():
        raise FileNotFoundError(
            f"Missing mesh at {config.MSH_PATH}; generate it with lobule_gmsh.py first."
        )
    mesh_data = gmshio.read_from_msh(str(config.MSH_PATH), MPI.COMM_WORLD, rank=0, gdim=2)
    domain = mesh_data.mesh
    cell_tags = mesh_data.cell_tags
    facet_tags = mesh_data.facet_tags
    domain.geometry.x[:] *= 1e-6  # µm -> m
    tree = geometry.bb_tree(domain, domain.topology.dim)

    _MESH_CACHE.update(domain=domain, cell_tags=cell_tags, facet_tags=facet_tags, tree=tree)
    return domain, cell_tags, facet_tags, tree


def _mesh_tag_mask(points_xyt_um, tag):
    from dolfinx import geometry

    domain, cell_tags, _facet_tags, tree = _load_mesh_data()

    points_m = np.zeros((len(points_xyt_um), 3), dtype=np.float64)
    points_m[:, :2] = points_xyt_um[:, :2] * 1e-6
    candidates = geometry.compute_collisions_points(tree, points_m)
    collisions = geometry.compute_colliding_cells(domain, candidates, points_m)

    mask = np.zeros(len(points_xyt_um), dtype=bool)
    for i in range(len(points_xyt_um)):
        cells = collisions.links(i)
        if len(cells) == 0:
            continue
        cell_mask = np.isin(cell_tags.indices, cells)
        if np.any(cell_tags.values[cell_mask] == tag):
            mask[i] = True
    return mask


def sample_until(generator, num_points, label, tag, batch_factor=4, max_rounds=50):
    kept = np.empty((0, 3))
    dropped_total = 0
    for _ in range(max_rounds):
        need = num_points - len(kept)
        if need <= 0:
            break
        batch = generator(max(need * batch_factor, need))
        mask = _mesh_tag_mask(batch, tag)
        dropped_total += int((~mask).sum())
        kept = np.vstack([kept, batch[mask]])
    if dropped_total:
        print(f"Dropped {dropped_total} candidate {label} outside tag {tag}")
    if len(kept) < num_points:
        raise RuntimeError(f"Could only place {len(kept)}/{num_points} points tagged {tag} for {label}")
    return kept[:num_points]


def generate_all_points(visualize=False):
    sinusoid_junc_points = round(POINTS["domains"]["sinusoid"] * 0.3)
    sinusoid_rect_points = POINTS["domains"]["sinusoid"] - sinusoid_junc_points

    results["domains"]["portal"] = sample_until(
        lambda n: generate_rectangle(
            x0, portal_y - portal_d / 2, junc_start_x, portal_y + portal_d / 2, n
        ),
        POINTS["domains"]["portal"],
        label="portal points",
        tag=DOMAIN_TAGS["portal"],
    )
    results["domains"]["artery"] = sample_until(
        lambda n: generate_rectangle(
            x0, artery_y - artery_d / 2, junc_start_x, artery_y + artery_d / 2, n
        ),
        POINTS["domains"]["artery"],
        label="artery points",
        tag=DOMAIN_TAGS["artery"],
    )
    results["domains"]["central"] = sample_until(
        lambda n: generate_circle(cv_center_x, cv_center_y, cv_r, n),
        POINTS["domains"]["central"],
        label="central points",
        tag=DOMAIN_TAGS["central"],
    )

    sinusoid_junc = sample_until(
        lambda n: generate_junction(
            junc_start_x, 0.0, junc_radius_big, junc_radius_small, n,
        ),
        sinusoid_junc_points,
        label="sinusoid junction points",
        tag=DOMAIN_TAGS["sinusoid"],
    )
    sinusoid_rect = sample_until(
        lambda n: generate_rectangle(junc_end_x, -sin_d / 2, ostium_x, sin_d / 2, n),
        sinusoid_rect_points,
        label="sinusoid channel points",
        tag=DOMAIN_TAGS["sinusoid"],
    )
    results["domains"]["sinusoid"] = np.vstack([sinusoid_junc, sinusoid_rect])

    results["interfaces"]["portal_sinusoid"] = generate_line_vertical(
        junc_start_x, portal_y - portal_d / 2, portal_y + portal_d / 2,
        POINTS["interfaces"]["portal_sinusoid"],
    )
    results["interfaces"]["artery_sinusoid"] = generate_line_vertical(
        junc_start_x, artery_y - artery_d / 2, artery_y + artery_d / 2,
        POINTS["interfaces"]["artery_sinusoid"],
    )
    results["interfaces"]["sinusoid_central"] = generate_line_vertical(
        ostium_x, -ostium_y, ostium_y, POINTS["interfaces"]["sinusoid_central"],
    )

    results["boundaries"]["portal"] = generate_line_vertical(
        x0, portal_y - portal_d / 2, portal_y + portal_d / 2, POINTS["boundaries"]["portal"],
    )
    results["boundaries"]["artery"] = generate_line_vertical(
        x0, artery_y - artery_d / 2, artery_y + artery_d / 2, POINTS["boundaries"]["artery"],
    )
    results["boundaries"]["central"] = generate_cv_outlet_arc(POINTS["boundaries"]["central"])

    if visualize:
        colors = {"portal": "blue", "artery": "red", "central": "green", "sinusoid": "purple"}
        for name, points in results["domains"].items():
            if points is not None:
                plt.scatter(points[:, 0], points[:, 1], s=1, color=colors[name], label=name)
        for points in results["interfaces"].values():
            if points is not None:
                plt.scatter(points[:, 0], points[:, 1], s=8, marker="^", color="black")
        for points in results["boundaries"].values():
            if points is not None:
                plt.scatter(points[:, 0], points[:, 1], s=8, marker="D", color="black")
        plt.xlabel("x (µm)")
        plt.ylabel("y (µm)")
        plt.title("Hepatic Lobule Collocation Points")
        plt.axis("equal")
        plt.legend(markerscale=4)
        plt.show()

    return results


def save_collocation_data(path):
    if any(v is None for v in results["domains"].values()):
        raise RuntimeError("Call generate_all_points() before saving.")

    os.makedirs(path, exist_ok=True)
    boundary_suffix = {"portal": "inlet", "artery": "inlet", "central": "outlet"}
    manifest = {"collocation": {}, "interfaces": {}, "boundaries": {}}

    for name, points in results["domains"].items():
        fname = f"collocation_{name}.npy"
        np.save(os.path.join(path, fname), points)
        manifest["collocation"][name] = {
            "file": fname,
            "n_points": len(points),
            "tag": DOMAIN_TAGS[name],
        }

    for name, points in results["interfaces"].items():
        a, b = name.split("_", 1)
        key = f"{a}__{b}"
        fname = f"interfaces_{key}.npy"
        np.save(os.path.join(path, fname), points)
        manifest["interfaces"][key] = {
            "file": fname,
            "n_points": len(points),
            "tag": INTERFACE_TAGS[key],
        }

    for name, points in results["boundaries"].items():
        key = f"{name}_{boundary_suffix[name]}"
        fname = f"boundaries_{key}.npy"
        np.save(os.path.join(path, fname), points)
        manifest["boundaries"][key] = {
            "file": fname,
            "n_points": len(points),
            "tag": BOUNDARY_TAGS[key],
        }

    with open(os.path.join(path, "manifest.json"), "w") as handle:
        json.dump(manifest, handle, indent=2)

    print(f"Saved collocation data to {path}")


if __name__ == "__main__":
    generate_all_points(visualize=False)
    save_collocation_data(str(config.COLLOCATION_DIR))
