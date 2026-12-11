from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import config
import solve_flow

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=sorted(config.OPERATING_POINTS))
    parser.add_argument("--out-dir", type=Path, default=config.DATASET_DIR)
    args = parser.parse_args()
    selected = args.only or list(config.OPERATING_POINTS)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    frozen = None
    if config.CALIBRATION_JSON.exists():
        frozen = float(json.loads(config.CALIBRATION_JSON.read_text())["permeability_m2"])

    index = {}
    for name in selected:
        target_mmhg = config.OPERATING_POINTS[name]
        target_pa = target_mmhg / config.MMHG_PER_PA
        if name == config.PRODUCTION_POINT and frozen is not None:
            print(f"\n=== {name}: reusing the frozen calibration K = {frozen:.6e} m^2 ===")
            result, _ = solve_flow.solve(frozen, verbose=False)
            permeability, history = frozen, []
        else:
            print(f"\n=== {name}: calibrating K for {target_mmhg:.1f} mmHg "
                  f"({target_pa:.1f} Pa) ===")
            permeability, result, history = solve_flow.calibrate_permeability(target_pa)
        out = config.dataset_path(name)
        subprocess.run([sys.executable, str(HERE / "export.py"),
                        "--k", repr(permeability), "--out", str(out),
                        "--figure", str(config.FIGURE_DIR / f"{name}_overview.png")],
                       check=True, cwd=str(HERE))
        subprocess.run([sys.executable, str(HERE.parent / "verify_dataset.py"), str(out)],
                       check=True)
        index[name] = {
            "target_mmhg": target_mmhg,
            "permeability_m2": permeability,
            "portal_to_central_mmhg": result["portal_to_central_mmhg"],
            "mean_speed_sinusoid_um_per_s": result["mean_speed_sinusoid_um_per_s"],
            "k_relative_to_reference": None,
            "permeability_context": config.permeability_context(permeability),
            "clinical_state": config.clinical_state(result["portal_to_central_mmhg"]),
            # elements across the Brinkman layer
            "brinkman_elements_per_layer":
                permeability ** 0.5 * 1e6 / config.MESH_LC_SINUSOID_WALL,
            "file": out.name,
            "calibration_iterations": len(history),
            "source": ("frozen production calibration"
                       if name == config.PRODUCTION_POINT and frozen is not None
                       else "calibrated to target"),
        }

    reference = index.get(config.PRODUCTION_POINT, {}).get("permeability_m2")
    for entry in index.values():
        if reference:
            entry["k_relative_to_reference"] = entry["permeability_m2"] / reference

    index_path = config.DATASET_INDEX
    index_path.write_text(json.dumps(
        {"provenance": config.provenance(), "points": index}, indent=2) + "\n")

    print(f"\n{'point':10s} {'target':>8s} {'achieved':>10s} {'K (m^2)':>12s} "
          f"{'K/K_ref':>8s}")
    for name, e in index.items():
        rel = e["k_relative_to_reference"]
        print(f"{name:10s} {e['target_mmhg']:7.1f}  {e['portal_to_central_mmhg']:9.3f}  "
              f"{e['permeability_m2']:12.4e} {(f'{rel:8.3f}' if rel else '       -')}")
    print(f"\nIndex written to: {index_path}")


if __name__ == "__main__":
    main()
