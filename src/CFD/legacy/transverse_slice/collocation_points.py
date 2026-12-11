from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats.qmc import LatinHypercube

_SYNTHETIC_DIR = Path(__file__).resolve().parent / "synthetic"
if str(_SYNTHETIC_DIR) not in sys.path:
    sys.path.insert(0, str(_SYNTHETIC_DIR))

import config
from lobule_gmsh import TAG_DOMAIN_PV, TAG_DOMAIN_HA, TAG_DOMAIN_SIN, TAG_DOMAIN_CV

# keep points off mesh facets, where point location is ambiguous
MARGIN_FRACTION = 0.01

VESSELS = {
    "portal": (config.SLICE_PV_CENTER, config.SLICE_PV_D / 2.0, TAG_DOMAIN_PV),
    "artery": (config.SLICE_HA_CENTER, config.SLICE_HA_D / 2.0, TAG_DOMAIN_HA),
    "central": (config.SLICE_CV_CENTER, config.SLICE_CV_D / 2.0, TAG_DOMAIN_CV),
}
INTERFACE_OF = {
    "portal__sinusoid": ("portal", config.TAG_INTERFACE_PV_SIN),
    "artery__sinusoid": ("artery", config.TAG_INTERFACE_HA_SIN),
    "sinusoid__central": ("central", config.TAG_INTERFACE_SIN_CV),
}


def _lhs(n, dimension, seed):
    return LatinHypercube(d=dimension, seed=seed).random(n)


def sample_disc(centre, radius, n, seed, margin):
    samples = _lhs(n, 2, seed)
    usable = max(radius - margin, radius * 0.5)
    r = usable * np.sqrt(samples[:, 0])
    theta = 2.0 * np.pi * samples[:, 1]
    return np.column_stack((centre[0] + r * np.cos(theta), centre[1] + r * np.sin(theta)))


def sample_circle(centre, radius, n, seed):
    theta = 2.0 * np.pi * _lhs(n, 1, seed)[:, 0]
    return np.column_stack((centre[0] + radius * np.cos(theta),
                            centre[1] + radius * np.sin(theta)))


def sample_bed(n, seed, margin):
    length, height = config.SLICE_DOMAIN_L, config.SLICE_DOMAIN_H
    collected, attempt = [], 0
    total = 0
    while total < n:
        batch = max(n * 2, 1024)
        samples = _lhs(batch, 2, seed + 1000 * attempt)
        points = np.column_stack((
            margin + samples[:, 0] * (length - 2 * margin),
            -height / 2.0 + margin + samples[:, 1] * (height - 2 * margin),
        ))
        keep = np.ones(len(points), dtype=bool)
        for centre, radius, _ in VESSELS.values():
            distance = np.hypot(points[:, 0] - centre[0], points[:, 1] - centre[1])
            keep &= distance > radius + margin
        collected.append(points[keep])
        total += int(keep.sum())
        attempt += 1
        if attempt > 50:
            raise RuntimeError("Rejection sampling failed to fill the sinusoidal bed")
    return np.vstack(collected)[:n]


def sample_outer_boundary(n, seed):
    length, height = config.SLICE_DOMAIN_L, config.SLICE_DOMAIN_H
    perimeter = 2.0 * (length + height)
    samples = _lhs(n, 1, seed)[:, 0] * perimeter
    points = np.empty((n, 2))
    for index, distance in enumerate(samples):
        if distance < length:
            points[index] = (distance, -height / 2.0)
        elif distance < length + height:
            points[index] = (length, -height / 2.0 + (distance - length))
        elif distance < 2 * length + height:
            points[index] = (length - (distance - length - height), height / 2.0)
        else:
            points[index] = (0.0, height / 2.0 - (distance - 2 * length - height))
    return points


def build():
    counts = config.SLICE_COLLOCATION_POINTS
    margin = MARGIN_FRACTION * min(radius for _, radius, _ in VESSELS.values())
    seed = config.COLLOCATION_SEED
    output_dir = config.SLICE_COLLOCATION_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "geometry": "transverse_slice",
        "mesh": config.SLICE_MSH_PATH.name,
        "coordinate_unit": "um",
        "steady": True,
        "columns": ["x", "y"],
        "margin_um": margin,
        "seed": seed,
        "domains": {}, "interfaces": {}, "boundaries": {},
    }

    def write(group, name, points, tag):
        path = output_dir / f"{group}_{name}.npy" if group != "domains" \
            else output_dir / f"collocation_{name}.npy"
        np.save(path, points)
        manifest[group][name] = {"file": path.name, "n_points": int(len(points)), "tag": tag}
        print(f"  {group:11s} {name:20s} {len(points):6d} -> {path.name}")

    for offset, (name, count) in enumerate(counts["domains"].items()):
        if name == "sinusoid":
            points = sample_bed(count, seed + 10 * offset, margin)
            write("domains", name, points, TAG_DOMAIN_SIN)
        else:
            centre, radius, tag = VESSELS[name]
            write("domains", name,
                  sample_disc(centre, radius, count, seed + 10 * offset, margin), tag)

    for offset, (name, count) in enumerate(counts["interfaces"].items()):
        vessel, tag = INTERFACE_OF[name]
        centre, radius, _ = VESSELS[vessel]
        write("interfaces", name, sample_circle(centre, radius, count, seed + 500 + offset), tag)

    for offset, (name, count) in enumerate(counts["boundaries"].items()):
        write("boundaries", name, sample_outer_boundary(count, seed + 900 + offset),
              config.TAG_FACET_WALL)

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify(manifest):
    output_dir = config.SLICE_COLLOCATION_DIR
    length, height = config.SLICE_DOMAIN_L, config.SLICE_DOMAIN_H
    problems = []

    def load(group, name):
        return np.load(output_dir / manifest[group][name]["file"])

    for name in manifest["domains"]:
        points = load("domains", name)
        if not (np.all(points[:, 0] >= -1e-9) and np.all(points[:, 0] <= length + 1e-9)
                and np.all(np.abs(points[:, 1]) <= height / 2.0 + 1e-9)):
            problems.append(f"{name}: points outside the slice rectangle")
        if name == "sinusoid":
            for vessel, (centre, radius, _) in VESSELS.items():
                distance = np.hypot(points[:, 0] - centre[0], points[:, 1] - centre[1])
                if distance.min() <= radius:
                    problems.append(f"sinusoid: {int((distance <= radius).sum())} points inside {vessel}")
        else:
            centre, radius, _ = VESSELS[name]
            distance = np.hypot(points[:, 0] - centre[0], points[:, 1] - centre[1])
            if distance.max() >= radius:
                problems.append(f"{name}: points outside its own lumen")

    for name, (vessel, _) in INTERFACE_OF.items():
        centre, radius, _ = VESSELS[vessel]
        points = load("interfaces", name)
        distance = np.hypot(points[:, 0] - centre[0], points[:, 1] - centre[1])
        if np.max(np.abs(distance - radius)) > 1e-9:
            problems.append(f"{name}: points off the interface circle")

    points = load("boundaries", "slice_boundary")
    on_edge = (np.isclose(points[:, 0], 0.0) | np.isclose(points[:, 0], length)
               | np.isclose(np.abs(points[:, 1]), height / 2.0))
    if not on_edge.all():
        problems.append(f"slice_boundary: {int((~on_edge).sum())} points off the perimeter")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Save a scatter plot of the points")
    args = parser.parse_args()

    print(f"Writing slice collocation points to {config.SLICE_COLLOCATION_DIR}")
    manifest = build()
    problems = verify(manifest)
    if problems:
        print("\nVERIFICATION FAILED:")
        for problem in problems:
            print(f"  - {problem}")
        raise SystemExit(1)
    print("\nAll points verified against their analytic regions.")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, axis = plt.subplots(figsize=(11, 4))
        for group in ("domains", "interfaces", "boundaries"):
            for name, info in manifest[group].items():
                points = np.load(config.SLICE_COLLOCATION_DIR / info["file"])
                axis.scatter(points[:, 0], points[:, 1], s=1.2, label=f"{group}/{name}")
        axis.set_aspect("equal")
        axis.set_xlabel("x (µm)")
        axis.set_ylabel("y (µm)")
        axis.legend(markerscale=8, fontsize=7, ncol=3, loc="upper center")
        path = config.SLICE_COLLOCATION_DIR / "collocation_slice.png"
        figure.savefig(path, dpi=160, bbox_inches="tight")
        print(f"Plot written to: {path}")


if __name__ == "__main__":
    main()
