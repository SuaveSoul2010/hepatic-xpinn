from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from dolfinx import geometry

import config
import solve_flow


def locate_cells(domain, points_um):
    points = np.zeros((len(points_um), 3), dtype=np.float64)
    points[:, :2] = points_um * 1e-6
    tree = geometry.bb_tree(domain, domain.topology.dim)
    candidates = geometry.compute_collisions_points(tree, points)
    collisions = geometry.compute_colliding_cells(domain, candidates, points)
    cells = np.full(len(points), -1, dtype=np.int32)
    for index in range(len(points)):
        links = collisions.links(index)
        if len(links):
            cells[index] = links[0]
    missing = np.flatnonzero(cells < 0)
    if len(missing):
        raise ValueError(
            f"{len(missing)} of {len(points)} collocation points lie outside the slice "
            f"mesh; examples (µm): {points_um[missing[:5]].tolist()}. "
            f"Regenerate points with collocation_points.py.")
    return points, cells


def evaluate(u_sol, p_sol, points_um):
    domain = u_sol.function_space.mesh
    points, cells = locate_cells(domain, points_um)
    velocity = u_sol.eval(points, cells).reshape(-1, 2)
    pressure = p_sol.eval(points, cells).reshape(-1)
    if not (np.isfinite(velocity).all() and np.isfinite(pressure).all()):
        raise ValueError("Field evaluation produced non-finite values")
    return velocity, pressure


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=float, required=True,
                        help="Calibrated permeability (m^2), from solve_flow --calibrate-k")
    parser.add_argument("--out", type=Path,
                        default=config.OUTPUT_DIR / "hepatic_xpinn_slice_dataset.npz")
    args = parser.parse_args()

    manifest_path = config.SLICE_COLLOCATION_DIR / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run collocation_points.py first.")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("mesh") != config.SLICE_MSH_PATH.name:
        raise ValueError(
            f"Collocation points were built for {manifest.get('mesh')}, "
            f"but config points at {config.SLICE_MSH_PATH.name}.")

    print(f"Solving slice at K = {args.k:.4e} m^2 ...")
    result, (u_sol, p_sol) = solve_flow.solve_slice(args.k)

    dataset = {}
    for group in ("domains", "interfaces", "boundaries"):
        dataset[group] = {}
        for name, info in manifest[group].items():
            points_um = np.load(config.SLICE_COLLOCATION_DIR / info["file"])
            velocity, pressure = evaluate(u_sol, p_sol, points_um)
            dataset[group][name] = {"xy": points_um, "u_gt": velocity, "p_gt": pressure}
            speed = np.linalg.norm(velocity, axis=1)
            print(f"  {group:11s} {name:20s} n={len(points_um):5d}  "
                  f"speed {speed.mean() * 1e6:8.1f} µm/s (max {speed.max() * 1e6:8.1f})  "
                  f"p {pressure.mean():+9.2f} Pa")

    # sparse noisy observations in the bed
    generator = np.random.default_rng(config.COLLOCATION_SEED)
    bed = dataset["domains"]["sinusoid"]
    count = int(len(bed["xy"]) * config.SPARSE_OBS_RATIO)
    indices = generator.choice(len(bed["xy"]), size=count, replace=False)
    dataset["sparse_observations"] = {
        "xy": bed["xy"][indices],
        "u_obs": bed["u_gt"][indices] + generator.normal(
            0.0, config.OBS_NOISE_STD * np.std(bed["u_gt"]), size=bed["u_gt"][indices].shape),
        "p_obs": bed["p_gt"][indices] + generator.normal(
            0.0, config.OBS_NOISE_STD * np.std(bed["p_gt"]), size=bed["p_gt"][indices].shape),
    }
    print(f"  sparse observations in the bed: {count}")

    # continuity is div u = s, so the source terms ship with the labels
    sources = {
        "portal": result["prescribed_flow"]["portal"] / float(result["areas_m2"]["1"]),
        "artery": result["prescribed_flow"]["artery"] / float(result["areas_m2"]["2"]),
        "sinusoid": 0.0,
        "central": result["prescribed_flow"]["central"] / float(result["areas_m2"]["4"]),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        data=dataset,
        K_gt=args.k,
        source_terms_per_s=sources,
        diagnostics=result,
        geometry="transverse_slice",
        steady=True,
        coordinate_unit="um",
        velocity_unit="m/s",
        pressure_unit="Pa",
        pressure_reference="mean central-vein lumen pressure = 0",
    )
    print(f"\nDataset written to: {args.out}")
    print(f"  K_gt = {args.k:.6e} m^2")
    print(f"  source terms (1/s): " + ", ".join(f"{k}={v:+.4e}" for k, v in sources.items()))
    print(f"  portal-central gradient: {result['portal_to_central_mmhg']:.3f} mmHg")


if __name__ == "__main__":
    main()
