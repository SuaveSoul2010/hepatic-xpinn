from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import config
from gci import richardson

QOIS = ("portal_to_central_pa", "artery_to_central_pa", "sinusoidal_bed_pa",
        "rms_speed_sinusoid_um_per_s", "rms_speed_central_um_per_s")


def regenerate(lc_coarse, lc_fine, lc_wall):
    env = os.environ.copy()
    env["CFD_MESH_LC_COARSE"] = str(lc_coarse)
    env["CFD_MESH_LC_FINE"] = str(lc_fine)
    # the wall layer has to refine too
    env["CFD_MESH_LC_WALL"] = str(lc_wall)
    subprocess.run([sys.executable, str(Path(__file__).with_name("lobule_gmsh_yjunction.py"))],
                   check=True, env=env, stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=float, default=config.K_VAL)
    parser.add_argument("--ratio", type=float, default=1.5)
    parser.add_argument("--fillet", type=float, default=None,
                        help="Override the fillet radius (0 reproduces the sharp ostium)")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.fillet is not None:
        os.environ["CFD_WALL_FILLET_R"] = str(args.fillet)

    import solve_flow_yjunction

    base_coarse = float(os.environ.get("CFD_MESH_LC_COARSE", config.MESH_LC_COARSE))
    base_fine = float(os.environ.get("CFD_MESH_LC_FINE", config.MESH_LC_FINE))
    base_wall = float(os.environ.get("CFD_MESH_LC_WALL", config.MESH_LC_SINUSOID_WALL))
    levels = [(base_coarse * args.ratio, base_fine * args.ratio, base_wall * args.ratio),
              (base_coarse, base_fine, base_wall),
              (base_coarse / args.ratio, base_fine / args.ratio, base_wall / args.ratio)]
    rows = []
    try:
        for lc_coarse, lc_fine, lc_wall in levels:
            print(f"  level lc=({lc_coarse:.4g}, {lc_fine:.4g}, wall {lc_wall:.4g}) um ...", flush=True)
            regenerate(lc_coarse, lc_fine, lc_wall)
            result, _ = solve_flow_yjunction.solve(args.k, verbose=True)
            result["mesh_lc_coarse_um"], result["mesh_lc_fine_um"] = lc_coarse, lc_fine
            result["mesh_lc_wall_um"] = lc_wall
            rows.append(result)
    finally:
        regenerate(base_coarse, base_fine, base_wall)

    report = {"permeability_m2": args.k, "refinement_ratio": args.ratio,
              "fillet_radius_um": config.WALL_FILLET_R,
              "levels": [{k: v for k, v in row.items() if not isinstance(v, dict)} for row in rows],
              "gci": {name: richardson([row[name] for row in rows], args.ratio) for name in QOIS}}

    print(f"\n=== Y-junction mesh convergence (r={args.ratio}, "
          f"fillet={config.WALL_FILLET_R} um) ===")
    for row in rows:
        print(f"  lc=({row['mesh_lc_coarse_um']:.4g},{row['mesh_lc_fine_um']:.4g})um  "
              f"nodes={row['n_nodes']:7d}  u-dofs={row['n_velocity_dofs']:8d}")
    print(f"  {'QoI':32s} {'fine':>14s} {'order':>7s} {'GCI_fine%':>11s}  status")
    for name, entry in report["gci"].items():
        order, gci = entry.get("observed_order"), entry.get("gci_fine_percent")
        print(f"  {name:32s} {entry['fine']:14.6e} "
              f"{(f'{order:7.3f}' if order is not None else '      -')} "
              f"{(f'{gci:11.4f}' if gci is not None else '          -')}  {entry['status']}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nJSON written to: {args.json}")


if __name__ == "__main__":
    main()
