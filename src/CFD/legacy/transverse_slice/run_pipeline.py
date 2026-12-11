from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import config

HERE = Path(__file__).resolve().parent
DATA_GEN = HERE.parent
STAGES = ("mesh", "calibrate", "collocation", "export", "validate", "convergence")
CALIBRATION_PATH = config.OUTPUT_DIR / "slice_calibration.json"


def run(script, arguments, env, label):
    command = [sys.executable, str(script), *arguments]
    print(f"\n=== {label} ===")
    print("    " + " ".join(command[1:]))
    started = time.monotonic()
    completed = subprocess.run(command, env=env, cwd=str(HERE))
    elapsed = time.monotonic() - started
    if completed.returncode != 0:
        raise SystemExit(f"\nPipeline stopped: {label} exited {completed.returncode}")
    print(f"    {label} finished in {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lc-coarse", type=float, default=None,
                        help="Coarse mesh characteristic length (µm)")
    parser.add_argument("--lc-fine", type=float, default=None,
                        help="Fine mesh characteristic length near vessel walls (µm)")
    parser.add_argument("--k", type=float, default=None,
                        help="Known permeability (m^2); skips the calibration stage")
    parser.add_argument("--target-mmhg", type=float, default=None,
                        help="Portal-central gradient calibration target")
    parser.add_argument("--convergence", action="store_true",
                        help="Also run the grid convergence study")
    parser.add_argument("--only", nargs="+", choices=STAGES, default=None,
                        help="Run only these stages")
    args = parser.parse_args()

    env = os.environ.copy()
    if args.lc_coarse is not None:
        env["CFD_MESH_LC_COARSE"] = str(args.lc_coarse)
    if args.lc_fine is not None:
        env["CFD_MESH_LC_FINE"] = str(args.lc_fine)

    selected = set(args.only) if args.only else set(STAGES)
    if not args.convergence and not args.only:
        selected.discard("convergence")
    if args.k is not None:
        selected.discard("calibrate")

    print("Transverse-slice pipeline")
    print(f"  mesh resolution: coarse={env.get('CFD_MESH_LC_COARSE', config.SLICE_MESH_LC_COARSE)} µm, "
          f"fine={env.get('CFD_MESH_LC_FINE', config.SLICE_MESH_LC_FINE)} µm")
    print(f"  stages: {', '.join(stage for stage in STAGES if stage in selected)}")

    if "mesh" in selected:
        run(HERE / "lobule_gmsh.py", [], env, "mesh")

    permeability = args.k
    if "calibrate" in selected:
        arguments = ["--calibrate-k", "--json", str(CALIBRATION_PATH)]
        if args.target_mmhg is not None:
            arguments += ["--target-mmhg", str(args.target_mmhg)]
        run(HERE / "solve_flow.py", arguments, env, "calibrate")
    if permeability is None:
        if not CALIBRATION_PATH.exists():
            raise SystemExit(
                f"No permeability available: pass --k or run the calibrate stage "
                f"(expected {CALIBRATION_PATH}).")
        permeability = float(json.loads(CALIBRATION_PATH.read_text())["permeability_m2"])
        print(f"\n  using calibrated K = {permeability:.6e} m^2 from {CALIBRATION_PATH.name}")

    if "collocation" in selected:
        run(DATA_GEN / "collocation_points.py", [], env, "collocation")

    if "export" in selected:
        run(HERE / "export.py", ["--k", repr(permeability)], env, "export")

    if "validate" in selected:
        run(HERE / "validate_simulation.py",
            ["--json", str(config.OUTPUT_DIR / "slice_validation_report.json")],
            env, "validate")

    if "convergence" in selected:
        run(HERE / "convergence_study.py",
            ["--k", repr(permeability), "--json",
             str(config.OUTPUT_DIR / "convergence_study.json")],
            env, "convergence")

    print(f"\nPipeline complete. K = {permeability:.6e} m^2")
    print(f"  dataset:    {config.OUTPUT_DIR / 'hepatic_xpinn_slice_dataset.npz'}")
    print(f"  validation: {config.OUTPUT_DIR / 'slice_validation_report.json'}")


if __name__ == "__main__":
    main()
