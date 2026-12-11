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
FAST_STAGES = ("mesh", "verify", "calibrate", "collocation", "export", "validate",
               "report", "selfcheck")
SLOW_STAGES = ("convergence", "sensitivity")
ALL_STAGES = ("mesh", "verify", "calibrate", "collocation", "export", "validate",
              "convergence", "sensitivity", "report", "selfcheck")
CALIBRATION_PATH = config.CALIBRATION_JSON


def run(script, arguments, env, label):
    command = [sys.executable, str(script), *arguments]
    print(f"\n{label}")
    print("    " + " ".join(str(a) for a in command[1:]))
    started = time.monotonic()
    completed = subprocess.run(command, env=env, cwd=str(HERE))
    if completed.returncode != 0:
        raise SystemExit(f"\nPipeline stopped: {label} exited {completed.returncode}")
    print(f"    done in {time.monotonic() - started:.1f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lc-coarse", type=float, help="Coarse element size (um)")
    parser.add_argument("--lc-fine", type=float, help="Fine element size (um)")
    parser.add_argument("--lc-wall", type=float, help="Element size at the sinusoid walls (um)")
    parser.add_argument("--lc-source", type=float, help="Element size at source boundaries (um)")
    parser.add_argument("--k", type=float, help="Known permeability; skips calibration")
    parser.add_argument("--target-mmhg", type=float, help="Gradient calibration target")

    parser.add_argument("--threads", type=int, default=1,
                        help="BLAS/MUMPS threads. 1 (default) makes the run "
                             "bit-reproducible; more is faster but not.")
    parser.add_argument("--full", action="store_true",
                        help="Also run mesh convergence and sensitivity")
    parser.add_argument("--only", nargs="+", choices=ALL_STAGES,
                        help="Run only these stages")
    args = parser.parse_args()

    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(args.threads)
    for value, name in ((args.lc_coarse, "CFD_MESH_LC_COARSE"),
                        (args.lc_fine, "CFD_MESH_LC_FINE"),
                        (args.lc_wall, "CFD_MESH_LC_WALL"),
                        (args.lc_source, "CFD_MESH_LC_SOURCE")):
        if value is not None:
            env[name] = str(value)

    if args.only:
        selected = set(args.only)
    else:
        selected = set(FAST_STAGES) | (set(SLOW_STAGES) if args.full else set())
    if args.k is not None:
        selected.discard("calibrate")

    print("Hepatic lobule pipeline")
    print(f"  mesh: coarse={env.get('CFD_MESH_LC_COARSE', config.MESH_LC_COARSE)} "
          f"fine={env.get('CFD_MESH_LC_FINE', config.MESH_LC_FINE)} "
          f"wall={env.get('CFD_MESH_LC_WALL', config.MESH_LC_SINUSOID_WALL)} "
          f"source={env.get('CFD_MESH_LC_SOURCE', config.MESH_LC_SOURCE_EDGE)} um")
    print(f"  threads: {args.threads}"
          f"{' (bit-reproducible)' if args.threads == 1 else ' (NOT bit-reproducible)'}")
    print(f"  stages: {', '.join(s for s in ALL_STAGES if s in selected)}")

    if "mesh" in selected:
        run(HERE / "lobule_gmsh.py", [], env, "mesh")
    if "verify" in selected:
        run(HERE / "verify_brinkman_channel.py",
            ["--json", config.GATE1_JSON], env,
            "verify (Gate 1)")

    permeability = args.k
    if "calibrate" in selected:
        arguments = ["--calibrate-k", "--json", CALIBRATION_PATH]
        if args.target_mmhg is not None:
            arguments += ["--target-mmhg", str(args.target_mmhg)]
        run(HERE / "solve_flow.py", arguments, env, "calibrate")
    if permeability is None:
        if not CALIBRATION_PATH.exists():
            raise SystemExit(f"No permeability available: pass --k or run calibrate "
                             f"(expected {CALIBRATION_PATH}).")
        history = json.loads(CALIBRATION_PATH.read_text())["calibration_history"]
        permeability = float(history[-1]["permeability_m2"])
        print(f"\n  using calibrated K = {permeability:.6e} m^2")

    if "collocation" in selected:
        run(DATA_GEN / "collocation_points.py", ["--plot"], env, "collocation")
    if "export" in selected:
        run(HERE / "export.py", ["--k", repr(permeability)], env, "export")
    if "validate" in selected:
        run(HERE / "validate.py",
            ["--k", repr(permeability), "--json", config.GATE3_JSON],
            env, "validate (Gate 3)")
    if "convergence" in selected:
        run(HERE / "convergence.py",
            ["--k", repr(permeability), "--json", config.GATE2_JSON], env, "convergence (Gate 2)")
    if "sensitivity" in selected:
        run(HERE / "sensitivity.py",
            ["--k", repr(permeability), "--json", config.SENSITIVITY_JSON], env, "sensitivity")
    if "report" in selected:
        run(HERE / "report.py", [], env, "report")
    if "selfcheck" in selected:
        run(DATA_GEN / "verify_dataset.py",
            [config.PRODUCTION_DATASET], env, "selfcheck")

    print(f"\nPipeline complete. K = {permeability:.6e} m^2")
    for label, path in (("dataset", config.PRODUCTION_DATASET),
                        ("report", config.REPORT_PATH)):
        print(f"  {label:10s} {path}")


if __name__ == "__main__":
    main()
