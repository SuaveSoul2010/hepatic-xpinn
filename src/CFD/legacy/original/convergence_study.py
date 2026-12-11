from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import ufl
import basix.ufl
from petsc4py import PETSc
from mpi4py import MPI
from dolfinx import fem, geometry
from dolfinx.io import gmsh as gmshio
from dolfinx.fem.petsc import NonlinearProblem

import config
from gci import SAFETY_FACTOR, richardson

COMM = MPI.COMM_WORLD

TAG_DOMAIN_CV = 4  # Domain_CentralVein, see lobule_gmsh.py
DEFAULT_REFINEMENT_RATIO = 2.0
MAX_PROBE_POINTS = 4000
PROBE_SEED = 0

# --transient only: end time, with QoIs averaged over the last window
TRANSIENT_END_S = 0.05
TRANSIENT_SAMPLE_WINDOW_S = 0.01


def assemble_scalar(expression):
    return float(COMM.allreduce(fem.assemble_scalar(fem.form(expression)), op=MPI.SUM))


def load_mesh():
    mesh_data = gmshio.read_from_msh(str(config.MSH_PATH), COMM, rank=0, gdim=2)
    domain = mesh_data.mesh
    domain.geometry.x[:] *= 1e-6  # micrometres -> metres
    return domain, mesh_data.cell_tags, mesh_data.facet_tags


def load_probe_points():
    files = sorted(Path(config.COLLOCATION_DIR).glob("collocation_*.npy"))
    if not files:
        return None
    points = np.vstack([np.asarray(np.load(path), dtype=float)[:, :2] for path in files])
    if len(points) > MAX_PROBE_POINTS:
        rng = np.random.default_rng(PROBE_SEED)
        points = points[np.sort(rng.choice(len(points), MAX_PROBE_POINTS, replace=False))]
    return points * 1e-6


def evaluate_probes(u_sol, p_sol, probe_points_m):
    domain = u_sol.function_space.mesh
    points = np.zeros((len(probe_points_m), 3), dtype=np.float64)
    points[:, :2] = probe_points_m
    tree = geometry.bb_tree(domain, domain.topology.dim)
    candidates = geometry.compute_collisions_points(tree, points)
    collisions = geometry.compute_colliding_cells(domain, candidates, points)
    cells = np.full(len(points), -1, dtype=np.int32)
    for index in range(len(points)):
        links = collisions.links(index)
        if len(links):
            cells[index] = links[0]
    found = cells >= 0
    velocity = np.full((len(points), 2), np.nan)
    pressure = np.full(len(points), np.nan)
    if found.any():
        velocity[found] = u_sol.eval(points[found], cells[found])
        pressure[found] = p_sol.eval(points[found], cells[found]).reshape(-1)
    return {"velocity": velocity, "pressure": pressure, "found": found}


def run_case(probe_points_m, dt_value=None, gamma=None, steady=True,
             end_time=TRANSIENT_END_S):
    gamma = config.GRAD_DIV_GAMMA if gamma is None else gamma
    domain, cell_tags, facet_tags = load_mesh()
    cell_type = domain.topology.cell_name()
    W = fem.functionspace(
        domain,
        basix.ufl.mixed_element([
            basix.ufl.element("Lagrange", cell_type, 2, shape=(domain.geometry.dim,)),
            basix.ufl.element("Lagrange", cell_type, 1),
        ]),
    )
    w = fem.Function(W)
    w_n = fem.Function(W)
    u, p = ufl.split(w)
    u_n, _ = ufl.split(w_n)
    v, q = ufl.TestFunctions(W)

    mu = fem.Constant(domain, config.MU_VAL)
    grad_div_gamma = fem.Constant(domain, gamma)
    DG0 = fem.functionspace(domain, ("DG", 0))
    rho = fem.Function(DG0)
    beta = fem.Function(DG0)
    alpha = fem.Function(DG0)
    for tag in config.TAG_VESSELS + [config.TAG_SINUSOID]:
        rho.x.array[cell_tags.find(tag)] = config.RHO_VAL
        beta.x.array[cell_tags.find(tag)] = 1.0
    alpha.x.array[cell_tags.find(config.TAG_SINUSOID)] = config.MU_VAL / config.K_VAL

    V, _ = W.sub(0).collapse()

    def axial_inlet(speed):
        inlet = fem.Function(V)
        inlet.interpolate(lambda x: np.vstack([
            np.full(x.shape[1], speed, dtype=PETSc.ScalarType),
            np.zeros(x.shape[1], dtype=PETSc.ScalarType),
        ]))
        return inlet

    bcs = [
        fem.dirichletbc(axial_inlet(config.U_HA_VAL),
                        fem.locate_dofs_topological((W.sub(0), V), 1, facet_tags.find(config.TAG_FACET_HA)), W.sub(0)),
        fem.dirichletbc(axial_inlet(config.U_PV_VAL),
                        fem.locate_dofs_topological((W.sub(0), V), 1, facet_tags.find(config.TAG_FACET_PV)), W.sub(0)),
        fem.dirichletbc(fem.Function(V),
                        fem.locate_dofs_topological((W.sub(0), V), 1, facet_tags.find(config.TAG_FACET_WALL)), W.sub(0)),
    ]

    dx = ufl.Measure("dx", domain=domain, subdomain_data=cell_tags)
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    normal = ufl.FacetNormal(domain)
    p_cv_outlet = fem.Constant(domain, PETSc.ScalarType(config.P_MEAN))

    F = (
        rho * beta * ufl.dot(ufl.grad(u) * u, v) * ufl.dx
        + mu * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
        - p * ufl.div(v) * ufl.dx + q * ufl.div(u) * ufl.dx
        + alpha * ufl.dot(u, v) * ufl.dx
        + p_cv_outlet * ufl.dot(v, normal) * ds(config.TAG_FACET_CV)
        + grad_div_gamma * ufl.div(u) * ufl.div(v) * ufl.dx
    )
    if not steady:
        if dt_value is None:
            raise ValueError("A transient case needs dt_value.")
        dt = fem.Constant(domain, dt_value)
        F += rho * beta * ufl.dot((u - u_n) / dt, v) * ufl.dx

    problem = NonlinearProblem(
        F, w, bcs=bcs, J=ufl.derivative(F, w),
        petsc_options={
            "ksp_type": "preonly", "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            "snes_rtol": 1e-10, "snes_atol": 1e-14, "snes_max_it": 50,
            "snes_error_if_not_converged": True,
        },
        petsc_options_prefix="conv_",
    )

    tags = {"portal": config.TAG_FACET_PV, "artery": config.TAG_FACET_HA,
            "outlet": config.TAG_FACET_CV, "wall": config.TAG_FACET_WALL}
    boundary_lengths = {name: assemble_scalar(1.0 * ds(tag)) for name, tag in tags.items()}
    area = assemble_scalar(1.0 * ufl.dx(domain=domain))

    def facet_average(field, name):
        return assemble_scalar(field * ds(tags[name])) / boundary_lengths[name]

    def boundary_rmse(field, target, name):
        return math.sqrt(
            assemble_scalar(ufl.inner(field - target, field - target) * ds(tags[name]))
            / boundary_lengths[name]
        )

    def measure(u_sol, p_sol):
        p_cv = facet_average(p_sol, "outlet")
        outward = {name: assemble_scalar(ufl.dot(u_sol, normal) * ds(tag))
                   for name, tag in tags.items()}
        q_in = -(outward["portal"] + outward["artery"])
        q_out = outward["outlet"]

        def rms_speed(domain_tag):
            sub_area = assemble_scalar(1.0 * dx(domain_tag))
            return math.sqrt(assemble_scalar(ufl.dot(u_sol, u_sol) * dx(domain_tag)) / sub_area)

        qois = {
            "dp_portal_to_cv_pa": facet_average(p_sol, "portal") - p_cv,
            "dp_artery_to_cv_pa": facet_average(p_sol, "artery") - p_cv,
            "total_dissipation_w_per_m": assemble_scalar(
                mu * ufl.inner(ufl.grad(u_sol), ufl.grad(u_sol)) * ufl.dx
                + alpha * ufl.dot(u_sol, u_sol) * ufl.dx
            ),
            "rms_speed_sinusoid_m_per_s": rms_speed(config.TAG_SINUSOID),
            "rms_speed_central_m_per_s": rms_speed(TAG_DOMAIN_CV),
        }
        diagnostics = {
            # fixed by the inlet data, so it only varies with the inlet length
            "outlet_flow_m2_per_s": q_out,
            "relative_mass_imbalance": abs(q_in - q_out) / max(abs(q_in), abs(q_out), 1e-30),
            # should fall toward zero, a consistency check
            "divergence_l2_per_s": math.sqrt(
                assemble_scalar(ufl.div(u_sol) ** 2 * ufl.dx(domain=domain)) / area),
            "portal_inlet_bc_rmse_m_per_s": boundary_rmse(
                u_sol, ufl.as_vector((config.U_PV_VAL, 0.0)), "portal"),
            "artery_inlet_bc_rmse_m_per_s": boundary_rmse(
                u_sol, ufl.as_vector((config.U_HA_VAL, 0.0)), "artery"),
            "wall_bc_rmse_m_per_s": boundary_rmse(u_sol, ufl.as_vector((0.0, 0.0)), "wall"),
        }
        return qois, diagnostics

    w.x.array[:] = 0.0
    w_n.x.array[:] = 0.0

    if steady:
        problem.solve()
        u_sol, p_sol = w.sub(0).collapse(), w.sub(1).collapse()
        qois, diagnostics = measure(u_sol, p_sol)
        n_steps = 0
    else:
        n_steps = max(1, int(round(end_time / dt_value)))
        sample_from = end_time - TRANSIENT_SAMPLE_WINDOW_S
        qoi_samples, diagnostic_samples = [], []
        for step in range(n_steps):
            t = (step + 1) * dt_value
            p_cv_outlet.value = config.P_MEAN + config.P_AMP * np.sin(
                2 * np.pi * config.FREQ * t)
            problem.solve()
            w_n.x.array[:] = w.x.array[:]
            if t < sample_from:
                continue
            u_sol, p_sol = w.sub(0).collapse(), w.sub(1).collapse()
            sampled_qois, sampled_diagnostics = measure(u_sol, p_sol)
            qoi_samples.append(sampled_qois)
            diagnostic_samples.append(sampled_diagnostics)
        if not qoi_samples:
            raise RuntimeError(
                f"dt={dt_value} produced no samples in the trailing "
                f"{TRANSIENT_SAMPLE_WINDOW_S} s window; shorten dt or widen the window.")
        qois = {key: float(np.mean([row[key] for row in qoi_samples])) for key in qoi_samples[0]}
        diagnostics = {key: float(np.mean([row[key] for row in diagnostic_samples]))
                       for key in diagnostic_samples[0]}
        u_sol, p_sol = w.sub(0).collapse(), w.sub(1).collapse()

    probes = evaluate_probes(u_sol, p_sol, probe_points_m) if probe_points_m is not None else None
    n_cells = domain.topology.index_map(domain.topology.dim).size_global
    row = {
        "n_nodes": int(domain.geometry.x.shape[0]),
        "n_cells": int(n_cells),
        "n_velocity_dofs": int(len(u_sol.x.array)),
        "h_eff_m": math.sqrt(area / n_cells),
        "grad_div_gamma": gamma,
        "steady": steady,
        "dt_s": None if steady else dt_value,
        "n_steps": n_steps,
        "qois": qois,
        "diagnostics": diagnostics,
    }
    return row, probes


def field_convergence(probe_sets):
    if any(probes is None for probes in probe_sets):
        return None
    common = np.logical_and.reduce([probes["found"] for probes in probe_sets])
    n_common = int(common.sum())
    if n_common == 0:
        return {"n_common_points": 0, "note": "no probe point lay inside every mesh"}
    reference = probe_sets[-1]
    ref_u = reference["velocity"][common]
    ref_p = reference["pressure"][common]
    ref_p_centred = ref_p - ref_p.mean()
    rows = []
    for probes in probe_sets:
        u_here = probes["velocity"][common]
        p_here = probes["pressure"][common]
        rows.append({
            "velocity_relative_l2": float(
                np.linalg.norm(u_here - ref_u) / max(np.linalg.norm(ref_u), 1e-30)),
            # remove the mean to compare the shape of the field
            "pressure_relative_l2": float(
                np.linalg.norm((p_here - p_here.mean()) - ref_p_centred)
                / max(np.linalg.norm(ref_p_centred), 1e-30)),
            "pressure_relative_l2_with_offset": float(
                np.linalg.norm(p_here - ref_p) / max(np.linalg.norm(ref_p), 1e-30)),
        })
    return {
        "n_common_points": n_common,
        "n_probe_points": int(len(common)),
        "per_level_vs_finest": rows,
    }


def regenerate_mesh(lc_coarse, lc_fine):
    env = os.environ.copy()
    env["CFD_MESH_LC_COARSE"] = str(lc_coarse)
    env["CFD_MESH_LC_FINE"] = str(lc_fine)
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("lobule_gmsh.py"))],
        check=True, env=env,
        stdout=subprocess.DEVNULL,
    )


def summarise(rows, probe_sets, ratio):
    qoi_names = list(rows[0]["qois"].keys())
    return {
        "levels": rows,
        "refinement_ratio": ratio,
        "gci": {name: richardson([row["qois"][name] for row in rows], ratio)
                for name in qoi_names},
        "field_convergence": field_convergence(probe_sets),
    }


def mesh_refinement_study(probe_points_m, ratio, steady, dt_value):
    base_coarse, base_fine = config.MESH_LC_COARSE, config.MESH_LC_FINE
    levels = [
        (base_coarse * ratio, base_fine * ratio),
        (base_coarse, base_fine),
        (base_coarse / ratio, base_fine / ratio),
    ]
    rows, probe_sets = [], []
    try:
        for lc_coarse, lc_fine in levels:
            print(f"  mesh level lc=({lc_coarse:.4g}, {lc_fine:.4g}) um ...", flush=True)
            regenerate_mesh(lc_coarse, lc_fine)
            row, probes = run_case(probe_points_m, dt_value=dt_value, steady=steady)
            row["mesh_lc_coarse_um"] = lc_coarse
            row["mesh_lc_fine_um"] = lc_fine
            rows.append(row)
            probe_sets.append(probes)
    finally:
        regenerate_mesh(base_coarse, base_fine)
    return summarise(rows, probe_sets, ratio)


def dt_refinement_study(probe_points_m, ratio, end_time):
    base_dt = config.DT_VAL
    # coarse -> fine
    dt_values = [base_dt * ratio, base_dt, base_dt / ratio]
    rows, probe_sets = [], []
    for dt_value in dt_values:
        print(f"  dt level {dt_value:.6g} s "
              f"({int(round(end_time / dt_value))} steps to t={end_time} s) ...", flush=True)
        row, probes = run_case(probe_points_m, dt_value=dt_value, steady=False, end_time=end_time)
        rows.append(row)
        probe_sets.append(probes)
    return summarise(rows, probe_sets, ratio)


def print_report(report):
    for study_name, study in report["convergence"].items():
        print(f"\n=== {study_name} (refinement ratio r={study['refinement_ratio']}) ===")
        print("  levels:")
        for row in study["levels"]:
            label = (f"lc=({row['mesh_lc_coarse_um']:.4g},{row['mesh_lc_fine_um']:.4g})um"
                     if "mesh_lc_coarse_um" in row else f"dt={row['dt_s']:.6g}s")
            print(f"    {label:34s} cells={row['n_cells']:8d} "
                  f"u-dofs={row['n_velocity_dofs']:9d} h_eff={row['h_eff_m']:.3e} m")
        print(f"  {'QoI':32s} {'fine':>14s} {'order':>7s} {'GCI_fine%':>11s}  status")
        for name, entry in study["gci"].items():
            order = entry.get("observed_order")
            gci = entry.get("gci_fine_percent")
            print(f"  {name:32s} {entry['fine']:14.6e} "
                  f"{(f'{order:7.3f}' if order is not None else '      -')} "
                  f"{(f'{gci:11.4f}' if gci is not None else '          -')}  {entry['status']}")
        print("  diagnostics (not convergence targets):")
        for name in study["levels"][0]["diagnostics"]:
            values = "  ".join(f"{row['diagnostics'][name]:.4e}" for row in study["levels"])
            print(f"    {name:34s} coarse->fine: {values}")
        fields = study["field_convergence"]
        if fields and fields.get("per_level_vs_finest"):
            print(f"  field error vs finest level "
                  f"({fields['n_common_points']}/{fields['n_probe_points']} probe points):")
            for row, entry in zip(study["levels"], fields["per_level_vs_finest"]):
                label = (f"lc_fine={row['mesh_lc_fine_um']:.4g}um"
                         if "mesh_lc_fine_um" in row else f"dt={row['dt_s']:.6g}s")
                print(f"    {label:24s} rel_L2(u)={row_fmt(entry['velocity_relative_l2'])}  "
                      f"rel_L2(p)={row_fmt(entry['pressure_relative_l2'])}")


def row_fmt(value):
    return f"{value:.4e}"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", type=Path, help="Write the JSON report to this path")
    parser.add_argument("--ratio", type=float, default=DEFAULT_REFINEMENT_RATIO,
                        help="Refinement ratio between levels (default 2.0)")
    parser.add_argument("--skip-mesh", action="store_true", help="Run only the dt study")
    parser.add_argument("--skip-dt", action="store_true", help="Run only the mesh study")
    parser.add_argument("--transient", action="store_true",
                        help="Solve transiently instead of steadily (needed once the "
                             "inlets carry a real waveform)")
    parser.add_argument("--end-time", type=float, default=TRANSIENT_END_S,
                        help="Physical end time shared by all transient levels")
    args = parser.parse_args()

    if args.ratio <= 1.0:
        parser.error("--ratio must be greater than 1")

    probe_points_m = load_probe_points()
    if probe_points_m is None:
        print("WARNING: no collocation points found; skipping field convergence.",
              file=sys.stderr)
    else:
        print(f"Sampling fields at {len(probe_points_m)} fixed collocation points.")

    report = {
        "reference_solver": {
            "dt_s": config.DT_VAL,
            "grad_div_gamma": config.GRAD_DIV_GAMMA,
            "mesh_lc_coarse_um": config.MESH_LC_COARSE,
            "mesh_lc_fine_um": config.MESH_LC_FINE,
            "mu_pa_s": config.MU_VAL,
            "permeability_m2": config.K_VAL,
            "u_pv_m_per_s": config.U_PV_VAL,
            "u_ha_m_per_s": config.U_HA_VAL,
            "steady": not args.transient,
            "refinement_ratio": args.ratio,
            "safety_factor": SAFETY_FACTOR,
        },
        "convergence": {},
    }

    if not args.skip_mesh:
        print(f"\nMesh refinement study (r={args.ratio}, "
              f"{'transient' if args.transient else 'steady'}):")
        report["convergence"]["mesh_refinement"] = mesh_refinement_study(
            probe_points_m, args.ratio, steady=not args.transient, dt_value=config.DT_VAL)

    if not args.skip_dt:
        if not args.transient:
            print("\nSkipping dt study: steady mode has no time discretisation. "
                  "Re-run with --transient once the inlet BCs are time-dependent.")
        else:
            print(f"\nTime-step refinement study (r={args.ratio}, "
                  f"end time {args.end_time} s):")
            report["convergence"]["dt_refinement"] = dt_refinement_study(
                probe_points_m, args.ratio, args.end_time)

    print_report(report)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nJSON report written to: {args.json}")


if __name__ == "__main__":
    main()
