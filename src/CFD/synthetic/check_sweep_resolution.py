import json
import math
import os
import subprocess
import sys

SYN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SYN)
import config

sweep_path = config.K_SWEEP_JSON
if not sweep_path.exists():
    raise SystemExit(f"Run sweep_permeability.py first; {sweep_path} is missing.")
sweep = json.loads(sweep_path.read_text())

# operating points from the sweep
healthy = sweep["healthy_permeability_m2"]
lowest = min(r["permeability_m2"] for r in sweep["rows"])
crossing = sweep["thresholds_m2"].get("csph_10mmhg") or healthy
K_VALUES = (healthy, crossing, lowest)
LABELS = ("healthy", "CSPH crossing", "lowest swept")

# production grading, restored at the end
BASE = {"CFD_MESH_LC_COARSE": str(config.MESH_LC_COARSE),
        "CFD_MESH_LC_FINE": str(config.MESH_LC_FINE),
        "CFD_MESH_LC_WALL": str(config.MESH_LC_SINUSOID_WALL),
        "CFD_MESH_LC_SOURCE": str(config.MESH_LC_SOURCE_EDGE)}


def build_mesh(env_overrides):
    subprocess.run([sys.executable, f"{SYN}/lobule_gmsh.py"],
                   env=dict(os.environ, **env_overrides), check=True,
                   stdout=subprocess.DEVNULL)


print(f"{'lc_wall':>8s} {'nodes':>8s} | " + " | ".join(f"{l:>20s}" for l in LABELS))
rows = []
try:
    for wall in (0.27, 0.13, 0.065):
        env = dict(BASE, CFD_MESH_LC_WALL=str(wall))
        build_mesh(env)
        for name in ("config", "lobule_gmsh", "solve_flow"):
            sys.modules.pop(name, None)
        os.environ.update(env)
        import solve_flow as sf
        cells, gradients = [], []
        for K in K_VALUES:
            r, _ = sf.solve(K, verbose=False)
            gradients.append(r["portal_to_central_mmhg"])
            cells.append(f"{r['portal_to_central_mmhg']:9.4f} ({math.sqrt(K)*1e6/wall:4.2f} e/l)")
            nodes = r["n_nodes"]
        rows.append({"lc_wall_um": wall, "n_nodes": nodes, "gradient_mmhg": gradients})
        print(f"{wall:8.3f} {nodes:8d} | " + " | ".join(cells))
finally:
    os.environ.update(BASE)
    build_mesh(BASE)
    print("  production mesh restored")

worst = max(abs(rows[-1]["gradient_mmhg"][i] - rows[0]["gradient_mmhg"][i])
            / rows[0]["gradient_mmhg"][i] for i in range(len(K_VALUES)))
print(f"\n  max relative change under 4x wall refinement: {worst:.2e}")
print(f"  {'converged' if worst < 1e-3 else 'NOT CONVERGED - the sweep needs finer grading'}")

out = config.K_SWEEP_RESOLUTION_JSON
out.write_text(json.dumps({
    "provenance": config.provenance(),
    "permeabilities_m2": dict(zip(LABELS, K_VALUES)),
    "levels": rows, "max_relative_change": worst,
    "converged": bool(worst < 1e-3)}, indent=2) + "\n")
print(f"  JSON written to: {out}")
