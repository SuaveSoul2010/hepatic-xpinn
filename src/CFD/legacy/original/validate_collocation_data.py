from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_SYNTHETIC_DIR = Path(__file__).resolve().parent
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

# max distance (µm) from a point to its facet
FACET_TOLERANCE_UM = 1.0


def _load_mesh_data():
    from mpi4py import MPI
    from dolfinx.io import gmsh as gmshio

    if not config.MSH_PATH.exists():
        raise FileNotFoundError(
            f"Missing mesh at {config.MSH_PATH}; generate it with lobule_gmsh.py first."
        )
    mesh_data = gmshio.read_from_msh(str(config.MSH_PATH), MPI.COMM_WORLD, rank=0, gdim=2)
    domain = mesh_data.mesh
    cell_tags = mesh_data.cell_tags
    facet_tags = mesh_data.facet_tags
    domain.geometry.x[:] *= 1e-6  # µm -> m, matches generation-time convention
    return domain, cell_tags, facet_tags


def _points_to_metres(points_um):
    points_m = np.zeros((len(points_um), 3), dtype=np.float64)
    points_m[:, :2] = points_um[:, :2] * 1e-6
    return points_m


def _cell_tag_matches(domain, cell_tags, points_um, required_tag):
    from dolfinx import geometry

    tree = geometry.bb_tree(domain, domain.topology.dim)
    points_m = _points_to_metres(points_um)
    candidates = geometry.compute_collisions_points(tree, points_m)
    colliding = geometry.compute_colliding_cells(domain, candidates, points_m)

    ok = np.zeros(len(points_um), dtype=bool)
    found_no_cell = np.zeros(len(points_um), dtype=bool)
    for i in range(len(points_um)):
        cells = colliding.links(i)
        if len(cells) == 0:
            found_no_cell[i] = True
            continue
        cell_mask = np.isin(cell_tags.indices, cells)
        ok[i] = np.any(cell_tags.values[cell_mask] == required_tag)
    return ok, found_no_cell


def _facet_distance_um(domain, facet_tags, required_tag, points_um):
    from dolfinx import geometry

    fdim = domain.topology.dim - 1
    entities = facet_tags.indices[facet_tags.values == required_tag]
    if len(entities) == 0:
        raise RuntimeError(f"No facets tagged {required_tag} found in mesh")

    # `entities` is positional in some dolfinx versions and keyword-only in others
    try:
        tree = geometry.bb_tree(domain, fdim, entities)
    except TypeError:
        tree = geometry.bb_tree(domain, fdim, entities=entities)
    try:
        midpoint_tree = geometry.create_midpoint_tree(domain, fdim, entities)
    except TypeError:
        midpoint_tree = geometry.create_midpoint_tree(domain, fdim, entities=entities)

    points_m = _points_to_metres(points_um)
    closest = geometry.compute_closest_entity(tree, midpoint_tree, domain, points_m)
    dist_m = np.sqrt(geometry.squared_distance(domain, fdim, closest, points_m))
    return dist_m * 1e6  # m -> µm


def validate_domains(data_dir, manifest, domain, cell_tags):
    records = []
    for name, tag in DOMAIN_TAGS.items():
        entry = manifest.get("collocation", {}).get(name)
        if entry is None:
            records.append(_missing_record("domain", name, tag))
            continue
        points = np.load(Path(data_dir) / entry["file"])
        ok, no_cell = _cell_tag_matches(domain, cell_tags, points, tag)
        total = len(points)
        correct = int(ok.sum())
        detail = ""
        if correct < total:
            parts = []
            if no_cell.any():
                parts.append(f"{int(no_cell.sum())} outside mesh")
            mistagged = int((~ok & ~no_cell).sum())
            if mistagged:
                parts.append(f"{mistagged} in wrong-tag cells")
            detail = ", ".join(parts)
        records.append(
            {"group": "domain", "name": name, "tag": tag, "total": total, "correct": correct, "detail": detail}
        )
    return records


def validate_interfaces(data_dir, manifest, domain, facet_tags, tol_um):
    records = []
    for key, tag in INTERFACE_TAGS.items():
        entry = manifest.get("interfaces", {}).get(key)
        if entry is None:
            records.append(_missing_record("interface", key, tag))
            continue
        points = np.load(Path(data_dir) / entry["file"])
        dist = _facet_distance_um(domain, facet_tags, tag, points)
        total = len(points)
        correct = int((dist <= tol_um).sum())
        detail = "" if correct == total else f"max dist {dist.max():.3f} um (tol {tol_um} um)"
        records.append(
            {"group": "interface", "name": key, "tag": tag, "total": total, "correct": correct, "detail": detail}
        )
    return records


def validate_boundaries(data_dir, manifest, domain, facet_tags, tol_um):
    records = []
    for key, tag in BOUNDARY_TAGS.items():
        entry = manifest.get("boundaries", {}).get(key)
        if entry is None:
            records.append(_missing_record("boundary", key, tag))
            continue
        points = np.load(Path(data_dir) / entry["file"])
        dist = _facet_distance_um(domain, facet_tags, tag, points)
        total = len(points)
        correct = int((dist <= tol_um).sum())
        detail = "" if correct == total else f"max dist {dist.max():.3f} um (tol {tol_um} um)"
        records.append(
            {"group": "boundary", "name": key, "tag": tag, "total": total, "correct": correct, "detail": detail}
        )
    return records


def _missing_record(group, name, tag):
    return {"group": group, "name": name, "tag": tag, "total": 0, "correct": 0, "detail": "missing from manifest"}


def run_validation(data_dir, tol_um=FACET_TOLERANCE_UM):
    data_dir = Path(data_dir)
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No manifest.json found at {data_dir}")
    with open(manifest_path) as handle:
        manifest = json.load(handle)

    domain, cell_tags, facet_tags = _load_mesh_data()

    records = []
    records += validate_domains(data_dir, manifest, domain, cell_tags)
    records += validate_interfaces(data_dir, manifest, domain, facet_tags, tol_um)
    records += validate_boundaries(data_dir, manifest, domain, facet_tags, tol_um)
    return records


def print_report(records, data_dir, tol_um):
    print(f"Collocation tag validation: {data_dir}\n")

    name_w = max(len(r["name"]) for r in records) + 2
    header = f"{'group':<10} {'name':<{name_w}} {'tag':>4} {'correct/total':>15} {'status':>8}  detail"
    print(header)
    print("-" * len(header))

    any_fail = False
    for r in records:
        total, correct = r["total"], r["correct"]
        ok = total > 0 and correct == total
        any_fail = any_fail or not ok
        status = "OK" if ok else "FAIL"
        ratio = f"{correct}/{total}"
        print(f"{r['group']:<10} {r['name']:<{name_w}} {r['tag']:>4} {ratio:>15} {status:>8}  {r['detail']}")

    print()
    if any_fail:
        print(f"FAILED: some points do not match their declared mesh tags (facet tolerance {tol_um} um).")
    else:
        print("OK: every point matches its declared mesh tag.")
    return any_fail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        default=str(config.COLLOCATION_DIR),
        help="Directory containing manifest.json and the saved .npy files (default: config.COLLOCATION_DIR)",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=FACET_TOLERANCE_UM,
        help=f"Max allowed distance (µm) from an interface/boundary point to its tagged facet (default: {FACET_TOLERANCE_UM})",
    )
    args = parser.parse_args()

    records = run_validation(args.data_dir, tol_um=args.tol)
    any_fail = print_report(records, args.data_dir, args.tol)
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
