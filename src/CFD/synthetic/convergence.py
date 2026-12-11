from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import config
import validate
from gci import richardson

MAX_PROBE_POINTS = 4000


def load_probes():
    files = sorted(config.COLLOCATION_DIR.glob("collocation_*.npy"))
    files = [f for f in files if not f.name.endswith("_tags.npy")]
    if not files:
        return None
    points = np.vstack([np.load(f) for f in files])
    if len(points) > MAX_PROBE_POINTS:
        rng = np.random.default_rng(config.COLLOCATION_SEED)
        points = points[np.sort(rng.choice(len(points), MAX_PROBE_POINTS, replace=False))]
    return points


def sample(solution, points_um):
    pts, cells = validate.locate(solution.domain, points_um)
    found = cells >= 0
    velocity = np.full((len(pts), 2), np.nan)
    pressure = np.full(len(pts), np.nan)
    if found.any():
        velocity[found] = solution.u.eval(pts[found], cells[found]).reshape(-1, 2)
        pressure[found] = solution.p.eval(pts[found], cells[found]).reshape(-1)
    return {"velocity": velocity, "pressure": pressure, "found": found}


def field_convergence(samples):
    if any(s is None for s in samples):
        return None
    common = np.logical_and.reduce([s["found"] for s in samples])
    if not common.any():
        return {"n_common_points": 0}
    reference = samples[-1]
    ref_u, ref_p = reference["velocity"][common], reference["pressure"][common]
    ref_p_centred = ref_p - ref_p.mean()
    rows = []
    for s in samples:
        u, pr = s["velocity"][common], s["pressure"][common]
        rows.append({
            "velocity_relative_l2": float(
                np.linalg.norm(u - ref_u) / max(np.linalg.norm(ref_u), 1e-30)),
            "pressure_relative_l2": float(
                np.linalg.norm((pr - pr.mean()) - ref_p_centred)
                / max(np.linalg.norm(ref_p_centred), 1e-30))})
    return {"n_common_points": int(common.sum()),
            "n_probe_points": int(len(common)), "per_level_vs_finest": rows}

QOIS = ("portal_to_central_pa", "artery_to_central_pa", "sinusoidal_bed_pa",
        "mean_speed_sinusoid_um_per_s", "rms_speed_central_um_per_s")


def regenerate(lc_coarse, lc_fine, lc_wall, lc_source):
    env = os.environ.copy()
    env["CFD_MESH_LC_COARSE"] = str(lc_coarse)
    env["CFD_MESH_LC_FINE"] = str(lc_fine)
    # the wall layer has to refine too, or it limits the error
    env["CFD_MESH_LC_WALL"] = str(lc_wall)
    env["CFD_MESH_LC_SOURCE"] = str(lc_source)
    subprocess.run([sys.executable, str(Path(__file__).with_name("lobule_gmsh.py"))],
                   check=True, env=env, stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=float, default=config.K_VAL)
    parser.add_argument("--ratio", type=float, default=1.5)
    parser.add_argument("--fillet", type=float, default=None,
                        help="Override the fillet radius (0 reproduces the sharp ostium)")
    parser.add_argument("--levels", type=int, default=4,
                        help="Number of systematically refined meshes (minimum 3)")
    # P3/P2 shows whether the results depend on element order
    parser.add_argument("--degree", type=int, default=2,
                        help="Velocity element degree (2 = production P2/P1)")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.fillet is not None:
        os.environ["CFD_WALL_FILLET_R"] = str(args.fillet)

    import solve_flow

    base_coarse = float(os.environ.get("CFD_MESH_LC_COARSE", config.MESH_LC_COARSE))
    base_fine = float(os.environ.get("CFD_MESH_LC_FINE", config.MESH_LC_FINE))
    base_wall = float(os.environ.get("CFD_MESH_LC_WALL", config.MESH_LC_SINUSOID_WALL))
    base_source = float(os.environ.get("CFD_MESH_LC_SOURCE", config.MESH_LC_SOURCE_EDGE))
    if args.levels < 3:
        parser.error("Richardson extrapolation needs at least three meshes")
    # coarsest first, four meshes give two overlapping triplets
    factors = [args.ratio ** (1 - i) for i in range(args.levels)]
    levels = [(base_coarse * f, base_fine * f, base_wall * f, base_source * f)
              for f in factors]
    rows, samples = [], []
    probes = load_probes()
    if probes is None:
        print('  no collocation points found; skipping field convergence')
    else:
        print(f'  sampling fields at {len(probes)} fixed collocation points')
    try:
        for lc_coarse, lc_fine, lc_wall, lc_source in levels:
            print(f"  level lc=({lc_coarse:.4g}, {lc_fine:.4g}, wall {lc_wall:.4g}, "
                  f"src {lc_source:.4g}) um ...", flush=True)
            regenerate(lc_coarse, lc_fine, lc_wall, lc_source)
            result, solution = solve_flow.solve(args.k, verbose=True,
                                                velocity_degree=args.degree)
            samples.append(sample(solution, probes) if probes is not None else None)
            result["mesh_lc_coarse_um"], result["mesh_lc_fine_um"] = lc_coarse, lc_fine
            result["mesh_lc_wall_um"] = lc_wall
            result["mesh_lc_source_um"] = lc_source
            rows.append(result)
    finally:
        regenerate(base_coarse, base_fine, base_wall, base_source)

    # one GCI per consecutive triplet
    triplets = [tuple(range(i, i + 3)) for i in range(len(rows) - 2)]
    gci_by_triplet = [
        {"levels": list(t),
         "gci": {name: richardson([rows[i][name] for i in t], args.ratio) for name in QOIS}}
        for t in triplets]
    report = {"permeability_m2": args.k, "refinement_ratio": args.ratio,
              "provenance": config.provenance(), "velocity_degree": args.degree,
              "n_levels": len(rows), "fillet_radius_um": config.WALL_FILLET_R,
              "levels": [{k: v for k, v in row.items() if not isinstance(v, dict)} for row in rows],
              "gci_by_triplet": gci_by_triplet,
              "gci": gci_by_triplet[-1]["gci"],
              "field_convergence": field_convergence(samples)}

    print(f"\nMesh convergence: {len(rows)} levels, r={args.ratio}, "
          f"fillet={config.WALL_FILLET_R} um, P{args.degree}/P{args.degree - 1}")
    for index, row in enumerate(rows):
        print(f"  L{index} lc=({row['mesh_lc_coarse_um']:.4g},{row['mesh_lc_fine_um']:.4g})um  "
              f"nodes={row['n_nodes']:7d}  u-dofs={row['n_velocity_dofs']:8d}")
    for entry in gci_by_triplet:
        label = "L" + "".join(str(i) for i in entry["levels"])
        print(f"\n  triplet {label}")
        print(f"  {'QoI':32s} {'finest':>14s} {'order':>7s} {'GCI%':>10s}  status")
        for name, item in entry["gci"].items():
            order, gci = item.get("observed_order"), item.get("gci_fine_percent")
            print(f"  {name:32s} {item['fine']:14.6e} "
                  f"{(f'{order:7.3f}' if order is not None else '      -')} "
                  f"{(f'{gci:10.4f}' if gci is not None else '         -')}  {item['status']}")

    if len(gci_by_triplet) > 1:
        print("\n  asymptotic-range check: observed order across triplets")
        print(f"  {'QoI':32s} " + "  ".join(f"{'L'+''.join(str(i) for i in e['levels']):>9s}"
                                            for e in gci_by_triplet) + "   drift")
        for name in QOIS:
            orders = [e["gci"][name].get("observed_order") for e in gci_by_triplet]
            shown = "  ".join(f"{o:9.3f}" if o is not None else "        -" for o in orders)
            valid = [o for o in orders if o is not None]
            drift = (f"{abs(valid[-1] - valid[0]):7.3f}" if len(valid) > 1 else "      -")
            print(f"  {name:32s} {shown}  {drift}")
        report["order_drift"] = {
            name: (lambda v: abs(v[-1] - v[0]) if len(v) > 1 else None)(
                [e["gci"][name].get("observed_order") for e in gci_by_triplet
                 if e["gci"][name].get("observed_order") is not None])
            for name in QOIS}

    fields = report.get("field_convergence")
    if fields and fields.get("per_level_vs_finest"):
        print(f"\n  field error at {fields['n_common_points']} collocation points "
              f"(relative L2 vs the finest level)")
        print(f"  {'level':>6s} {'nodes':>8s} {'velocity':>12s} {'pressure':>12s}")
        for index, (row, entry) in enumerate(zip(rows, fields["per_level_vs_finest"])):
            print(f"  {'L' + str(index):>6s} {row['n_nodes']:8d} "
                  f"{entry['velocity_relative_l2']:12.4e} "
                  f"{entry['pressure_relative_l2']:12.4e}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nJSON written to: {args.json}")


if __name__ == "__main__":
    main()
