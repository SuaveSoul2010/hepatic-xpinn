from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import h5py
import ufl
from mpi4py import MPI
from dolfinx import fem
from dolfinx.io import gmsh as gmshio

import config

def assemble_scalar(expression):
    return float(MPI.COMM_WORLD.allreduce(fem.assemble_scalar(fem.form(expression)), op=MPI.SUM))


def rms_boundary(expression, ds, tag, boundary_length):
    return float(np.sqrt(assemble_scalar(ufl.inner(expression, expression) * ds(tag)) / boundary_length))


def relative_l2(current, reference):
    reference_norm = np.linalg.norm(reference.ravel())
    return float(np.linalg.norm((current - reference).ravel()) / max(reference_norm, 1e-30))


def history_at(times, history, query_time):
    if not times[0] <= query_time <= times[-1]:
        raise ValueError("Periodic comparison would require extrapolation")
    upper = int(np.searchsorted(times, query_time, side="left"))
    if upper == 0 or np.isclose(times[upper], query_time):
        return history[upper]
    lower = upper - 1
    weight = (query_time - times[lower]) / (times[upper] - times[lower])
    return (1.0 - weight) * history[lower] + weight * history[upper]


def validate(cache_path: Path):
    data = np.load(cache_path)
    required = {"time", "velocity", "pressure", "coords", "native_p2_store",
                "portal_inflow", "artery_inflow", "outlet_flow", "runtime_mass_imbalance",
                "runtime_divergence_l2", "runtime_portal_inlet_velocity_rmse",
                "runtime_artery_inlet_velocity_rmse", "runtime_wall_velocity_rmse"}
    missing = required - set(data.files)
    if missing:
        raise ValueError(f"Cache is missing arrays: {sorted(missing)}")
    cache_version = int(np.asarray(data["cache_format_version"]).item()) if "cache_format_version" in data.files else None
    inlet_convention = str(np.asarray(data["inlet_velocity_convention"]).item()) if "inlet_velocity_convention" in data.files else None
    if cache_version != config.CACHE_FORMAT_VERSION or inlet_convention != "axial_x_only":
        raise ValueError(
            "Cache was generated with an outdated solver setup; rerun solve_flow.py "
            f"(expected cache_format_version={config.CACHE_FORMAT_VERSION})."
        )
    times = np.asarray(data["time"], dtype=float)
    velocities = np.asarray(data["velocity"], dtype=float)
    pressures = np.asarray(data["pressure"], dtype=float)
    portal_inflow_runtime = np.asarray(data["portal_inflow"], dtype=float)
    artery_inflow_runtime = np.asarray(data["artery_inflow"], dtype=float)
    outlet_flow_runtime = np.asarray(data["outlet_flow"], dtype=float)
    mass_error_runtime = np.asarray(data["runtime_mass_imbalance"], dtype=float)
    divergence_runtime = np.asarray(data["runtime_divergence_l2"], dtype=float)
    portal_bc_runtime = np.asarray(data["runtime_portal_inlet_velocity_rmse"], dtype=float)
    artery_bc_runtime = np.asarray(data["runtime_artery_inlet_velocity_rmse"], dtype=float)
    wall_bc_runtime = np.asarray(data["runtime_wall_velocity_rmse"], dtype=float)
    native_p2_path = cache_path.parent / str(np.asarray(data["native_p2_store"]).item())
    if not native_p2_path.exists():
        raise FileNotFoundError(f"Missing native P2 store: {native_p2_path}. Rerun solve_flow.py.")
    native_p2_file = h5py.File(native_p2_path, "r")
    for name in ("time", "velocity", "dof_coords"):
        if name not in native_p2_file:
            native_p2_file.close()
            raise ValueError(f"Native P2 store is missing dataset '{name}'. Rerun solve_flow.py.")
    velocity_p2 = native_p2_file["velocity"]
    velocity_p2_coords = np.asarray(native_p2_file["dof_coords"], dtype=float)
    if not np.allclose(np.asarray(native_p2_file["time"], dtype=float), times):
        native_p2_file.close()
        raise ValueError("Native P2 and raw-cache time arrays differ. Rerun solve_flow.py.")
    if times.ndim != 1 or len(times) < 2 or not np.all(np.diff(times) > 0):
        raise ValueError("time must contain at least two strictly increasing samples")
    if velocities.ndim != 3 or velocities.shape[0] != len(times) or velocities.shape[2] != 2:
        raise ValueError("velocity must have shape (n_times, n_nodes, 2)")
    if pressures.shape != velocities.shape[:2]:
        raise ValueError("pressure must have shape (n_times, n_nodes)")
    if velocity_p2.ndim != 2 or velocity_p2.shape[0] != len(times):
        native_p2_file.close()
        raise ValueError("velocity_p2 must have shape (n_times, n_velocity_dofs)")
    if velocity_p2_coords.shape != (velocity_p2.shape[1] // 2, 2) or velocity_p2.shape[1] % 2:
        native_p2_file.close()
        raise ValueError("velocity_p2_dof_coords must describe each two-component P2 block DOF")
    runtime_arrays = (portal_inflow_runtime, artery_inflow_runtime, outlet_flow_runtime,
                      mass_error_runtime, divergence_runtime, portal_bc_runtime,
                      artery_bc_runtime, wall_bc_runtime)
    if any(array.shape != (len(times),) for array in runtime_arrays):
        raise ValueError("Runtime diagnostics must have shape (n_times,)")
    if not all(np.isfinite(array).all() for array in (times, velocities, pressures, velocity_p2_coords)):
        native_p2_file.close()
        raise ValueError("Cache contains NaN or infinity")

    mesh_data = gmshio.read_from_msh(str(config.MSH_PATH), MPI.COMM_WORLD, rank=0, gdim=2)
    domain, facet_tags = mesh_data.mesh, mesh_data.facet_tags
    if domain.comm.size != 1:
        raise RuntimeError("This rank-local cache format must be validated with one MPI rank.")
    # mesh is in micrometers, assembly in SI
    domain.geometry.x[:] *= 1e-6
    # use the pressure space's node order
    Q = fem.functionspace(domain, ("Lagrange", 1))
    coords_m = Q.tabulate_dof_coordinates()[:, :2].copy()
    if velocities.shape[1] != len(coords_m):
        raise ValueError(f"Cache has {velocities.shape[1]} nodes, mesh has {len(coords_m)}; regenerate it.")

    # map the saved node order onto the current mesh
    remap_indices = None
    if "coords" in data.files:
        try:
            from scipy.spatial import cKDTree
            saved_coords = np.asarray(data["coords"], dtype=float)
            # saved in meters
            tree = cKDTree(coords_m)
            _, remap_indices = tree.query(saved_coords)
            if len(remap_indices) != len(coords_m):
                # a length mismatch isn't fatal
                remap_indices = remap_indices.astype(int)
        except Exception:
            remap_indices = None

    V = fem.functionspace(domain, ("Lagrange", 1, (domain.geometry.dim,)))
    u, p = fem.Function(V), fem.Function(Q)
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    normal = ufl.FacetNormal(domain)
    area = assemble_scalar(1.0 * ufl.dx(domain=domain))
    tags = {"portal": config.TAG_FACET_PV, "artery": config.TAG_FACET_HA,
            "outlet": config.TAG_FACET_CV, "wall": config.TAG_FACET_WALL}
    lengths = {name: assemble_scalar(1.0 * ds(tag)) for name, tag in tags.items()}
    if any(length <= 0.0 for length in lengths.values()):
        raise ValueError(f"Empty or missing facet tag: {lengths}")

    inlet_target = {"portal": ufl.as_vector((config.U_PV_VAL, 0.0)),
                    "artery": ufl.as_vector((config.U_HA_VAL, 0.0))}
    steps = []
    for index, time in enumerate(times):
        if remap_indices is None:
            u.x.array[:] = velocities[index].reshape(-1)
        else:
            # reorder saved velocity nodes
            reordered = velocities[index][remap_indices]
            u.x.array[:] = reordered.reshape(-1)
        p.x.array[:] = pressures[index]
        u.x.scatter_forward()
        p.x.scatter_forward()
        outward_flux = {name: assemble_scalar(ufl.dot(u, normal) * ds(tag)) for name, tag in tags.items()}
        portal_inflow, artery_inflow = -outward_flux["portal"], -outward_flux["artery"]
        total_inflow, outlet_flow = portal_inflow + artery_inflow, outward_flux["outlet"]
        mass_error = abs(total_inflow - outlet_flow) / max(abs(total_inflow), abs(outlet_flow), 1e-30)
        speed = np.linalg.norm(velocities[index], axis=1)
        steps.append({
            "time_s": float(time),
            "mean_speed_m_per_s": float(speed.mean()), "max_speed_m_per_s": float(speed.max()),
            "mean_pressure_pa": float(pressures[index].mean()), "pressure_std_pa": float(pressures[index].std()),
            "portal_inflow_m2_per_s": portal_inflow, "artery_inflow_m2_per_s": artery_inflow,
            "outlet_flow_m2_per_s": outlet_flow, "relative_mass_imbalance": mass_error,
            "divergence_l2_per_s": float(np.sqrt(assemble_scalar(ufl.div(u) ** 2 * ufl.dx) / area)),
            "p1_portal_inlet_velocity_rmse_m_per_s": rms_boundary(u - inlet_target["portal"], ds, tags["portal"], lengths["portal"]),
            "p1_artery_inlet_velocity_rmse_m_per_s": rms_boundary(u - inlet_target["artery"], ds, tags["artery"], lengths["artery"]),
            "p1_wall_velocity_rmse_m_per_s": rms_boundary(u, ds, tags["wall"], lengths["wall"]),
            "runtime_portal_inflow_m2_per_s": float(portal_inflow_runtime[index]),
            "runtime_artery_inflow_m2_per_s": float(artery_inflow_runtime[index]),
            "runtime_outlet_flow_m2_per_s": float(outlet_flow_runtime[index]),
            "runtime_relative_mass_imbalance": float(mass_error_runtime[index]),
            "runtime_divergence_l2_per_s": float(divergence_runtime[index]),
            "runtime_portal_inlet_velocity_rmse_m_per_s": float(portal_bc_runtime[index]),
            "runtime_artery_inlet_velocity_rmse_m_per_s": float(artery_bc_runtime[index]),
            "runtime_wall_velocity_rmse_m_per_s": float(wall_bc_runtime[index]),
        })

    maximum = lambda key: max(step[key] for step in steps)
    report = {
        "cache": {"source": str(cache_path), "n_times": int(len(times)), "n_p1_nodes": int(len(coords_m)),
                  "n_p2_velocity_dofs": int(velocity_p2.shape[1]),
                  "time_start_s": float(times[0]), "time_end_s": float(times[-1]),
                  "dt_min_s": float(np.diff(times).min()), "dt_max_s": float(np.diff(times).max())},
        "mesh": {"area_m2": area, "x_span_m": float(np.ptp(coords_m[:, 0])),
                 "y_span_m": float(np.ptp(coords_m[:, 1])), "boundary_lengths_m": lengths},
        "summary": {"peak_speed_m_per_s": maximum("max_speed_m_per_s"),
                    "max_relative_mass_imbalance": maximum("runtime_relative_mass_imbalance"),
                    "max_divergence_l2_per_s": maximum("runtime_divergence_l2_per_s"),
                    "max_p1_divergence_l2_per_s": maximum("divergence_l2_per_s"),
                    "max_portal_inlet_velocity_rmse_m_per_s": maximum("runtime_portal_inlet_velocity_rmse_m_per_s"),
                    "max_artery_inlet_velocity_rmse_m_per_s": maximum("runtime_artery_inlet_velocity_rmse_m_per_s"),
                    "max_wall_velocity_rmse_m_per_s": maximum("runtime_wall_velocity_rmse_m_per_s"),
                    "max_p1_portal_inlet_velocity_rmse_m_per_s": maximum("p1_portal_inlet_velocity_rmse_m_per_s"),
                    "max_p1_artery_inlet_velocity_rmse_m_per_s": maximum("p1_artery_inlet_velocity_rmse_m_per_s")},
        "per_time_step": steps,
    }
    try:
        period = 1.0 / config.FREQ
        if times[-1] - period >= times[0]:
            report["periodicity"] = {"cycle_period_s": period,
                "velocity_relative_l2_at_final_cycle": relative_l2(velocity_p2[-1], history_at(times, velocity_p2, times[-1] - period)),
                "pressure_relative_l2_at_final_cycle": relative_l2(pressures[-1], history_at(times, pressures, times[-1] - period))}
        else:
            report["periodicity"] = {"not_evaluated": "saved interval is shorter than one cardiac cycle"}
        return report
    finally:
        native_p2_file.close()


def print_report(report):
    cache, mesh, summary = report["cache"], report["mesh"], report["summary"]
    print("CFD verification report")
    print(f"Cache: {cache['n_times']} saved states; {cache['n_p1_nodes']} P1 nodes; "
          f"{cache['n_p2_velocity_dofs']} native P2 velocity DOFs; "
          f"t={cache['time_start_s']:.3f}–{cache['time_end_s']:.3f} s")
    print(f"Mesh spans: {mesh['x_span_m']:.3e} m × {mesh['y_span_m']:.3e} m")
    print("Fluxes are m²/s per unit out-of-plane thickness, since this is a 2D model.")
    labels = [("Peak speed", "peak_speed_m_per_s", "m/s"), ("Max relative mass imbalance", "max_relative_mass_imbalance", ""),
              ("Max ||div u||_L2 (P2 runtime)", "max_divergence_l2_per_s", "1/s"),
              ("Max ||div u||_L2 (P1 cache)", "max_p1_divergence_l2_per_s", "1/s"),
              ("Portal inlet BC RMSE", "max_portal_inlet_velocity_rmse_m_per_s", "m/s"),
              ("Artery inlet BC RMSE", "max_artery_inlet_velocity_rmse_m_per_s", "m/s"), ("Wall no-slip RMSE", "max_wall_velocity_rmse_m_per_s", "m/s")]
    for label, key, unit in labels:
        print(f"{label + ':':34s} {summary[key]:.6e} {unit}")
    periodicity = report["periodicity"]
    if "not_evaluated" in periodicity:
        print(f"Periodicity: {periodicity['not_evaluated']}")
    else:
        print(f"Final-cycle velocity relative L2: {periodicity['velocity_relative_l2_at_final_cycle']:.6e}")
        print(f"Final-cycle pressure relative L2: {periodicity['pressure_relative_l2_at_final_cycle']:.6e}")
    print("\nP2 runtime divergence is the authoritative incompressibility metric; "
          "P1 cache divergence is inflated by interpolation.")
    if (convergence := report.get("convergence")):
        print("\n--- Convergence study (see JSON for details) ---")
        for study_name, study in convergence.items():
            print(f"{study_name}:")
            for row in study:
                parts = ", ".join(f"{key}={value:.4e}" if isinstance(value, float) else f"{key}={value}"
                                  for key, value in row.items())
                print(f"  {parts}")
    else:
        print("\nRun convergence_study.py for mesh/time-step refinement checks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=config.OUTPUT_DIR / "raw_sim_cache.npz")
    parser.add_argument("--json", type=Path, help="Optional output path for a JSON report")
    args = parser.parse_args()
    if not args.cache.exists():
        raise FileNotFoundError(f"Missing simulation cache: {args.cache}")
    report = validate(args.cache)
    print_report(report)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"JSON report written to: {args.json}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"VALIDATION FAILED: {error}", file=sys.stderr)
        raise
