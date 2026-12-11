from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import ufl
import basix.ufl
from petsc4py import PETSc
from mpi4py import MPI
from dolfinx import fem, mesh as dmesh
from dolfinx.fem.petsc import NonlinearProblem

import config

COMM = MPI.COMM_WORLD

HALF_HEIGHT = 25e-6   # m
LENGTH = 200e-6       # m
TARGET_PEAK_SPEED = 3e-4  # m/s, so every case runs at a physiological speed
# elements across the Brinkman layer
ELEMENTS_PER_LAYER = 4.0
MAX_NY = 512


def assemble_scalar(expression):
    return float(COMM.allreduce(fem.assemble_scalar(fem.form(expression)), op=MPI.SUM))


def pressure_gradient(permeability, target_peak=TARGET_PEAK_SPEED):
    ratio = HALF_HEIGHT / math.sqrt(permeability)
    # tends to Poiseuille as K grows
    shape = 1.0 - 1.0 / math.cosh(ratio)
    return target_peak * config.MU_VAL / (permeability * shape)


def analytical_profile(y, permeability, gradient):
    ratio = HALF_HEIGHT / math.sqrt(permeability)
    return (gradient * permeability / config.MU_VAL) * (
        1.0 - np.cosh(y / math.sqrt(permeability)) / math.cosh(ratio))


def solve_channel(permeability, nx, ny, gamma=None, velocity_degree=2):
    gamma = config.GRAD_DIV_GAMMA if gamma is None else gamma
    gradient = pressure_gradient(permeability)

    domain = dmesh.create_rectangle(
        COMM, [np.array([0.0, -HALF_HEIGHT]), np.array([LENGTH, HALF_HEIGHT])],
        [nx, ny], dmesh.CellType.triangle)
    cell_type = domain.topology.cell_name()
    W = fem.functionspace(
        domain,
        basix.ufl.mixed_element([
            basix.ufl.element("Lagrange", cell_type, velocity_degree,
                              shape=(domain.geometry.dim,)),
            basix.ufl.element("Lagrange", cell_type, velocity_degree - 1),
        ]),
    )
    w = fem.Function(W)
    u, p = ufl.split(w)
    v, q = ufl.TestFunctions(W)

    tol = 1e-12

    def walls(x):
        return (np.isclose(x[1], -HALF_HEIGHT, atol=tol)
                | np.isclose(x[1], HALF_HEIGHT, atol=tol))

    def inlet(x):
        return np.isclose(x[0], 0.0, atol=tol)

    def outlet(x):
        return np.isclose(x[0], LENGTH, atol=tol)

    V, _ = W.sub(0).collapse()
    wall_facets = dmesh.locate_entities_boundary(domain, 1, walls)
    bcs = [fem.dirichletbc(
        fem.Function(V),
        fem.locate_dofs_topological((W.sub(0), V), 1, wall_facets), W.sub(0))]

    facet_indices, facet_markers = [], []
    for marker, locator in ((1, inlet), (2, outlet)):
        facets = dmesh.locate_entities_boundary(domain, 1, locator)
        facet_indices.append(facets)
        facet_markers.append(np.full(len(facets), marker, dtype=np.int32))
    order = np.argsort(np.concatenate(facet_indices))
    facet_tags = dmesh.meshtags(domain, 1, np.concatenate(facet_indices)[order],
                                np.concatenate(facet_markers)[order])
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    normal = ufl.FacetNormal(domain)

    mu = fem.Constant(domain, config.MU_VAL)
    rho = fem.Constant(domain, config.RHO_VAL)
    alpha = fem.Constant(domain, config.MU_VAL / permeability)
    grad_div_gamma = fem.Constant(domain, gamma)
    p_inlet = fem.Constant(domain, PETSc.ScalarType(gradient * LENGTH))
    p_outlet = fem.Constant(domain, PETSc.ScalarType(0.0))

    # same weak form as the lobule solver
    F = (
        rho * ufl.dot(ufl.grad(u) * u, v) * ufl.dx
        + mu * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
        - p * ufl.div(v) * ufl.dx + q * ufl.div(u) * ufl.dx
        + alpha * ufl.dot(u, v) * ufl.dx
        + grad_div_gamma * ufl.div(u) * ufl.div(v) * ufl.dx
        + p_inlet * ufl.dot(v, normal) * ds(1)
        + p_outlet * ufl.dot(v, normal) * ds(2)
    )
    problem = NonlinearProblem(
        F, w, bcs=bcs, J=ufl.derivative(F, w),
        petsc_options={"ksp_type": "preonly", "pc_type": "lu",
                       "pc_factor_mat_solver_type": "mumps",
                       "snes_rtol": 1e-12, "snes_atol": 1e-16, "snes_max_it": 50,
                       "snes_error_if_not_converged": True},
        petsc_options_prefix="brinkman_verify_")
    problem.solve()

    u_sol = w.sub(0).collapse()
    y = ufl.SpatialCoordinate(domain)[1]
    root_k = math.sqrt(permeability)
    exact_x = (gradient * permeability / config.MU_VAL) * (
        1.0 - ufl.cosh(y / root_k) / math.cosh(HALF_HEIGHT / root_k))
    exact = ufl.as_vector((exact_x, 0.0))
    error_l2 = math.sqrt(assemble_scalar(ufl.dot(u_sol - exact, u_sol - exact) * ufl.dx))
    reference_l2 = math.sqrt(assemble_scalar(ufl.dot(exact, exact) * ufl.dx))
    peak = float(np.max(u_sol.x.array.reshape(-1, 2)[:, 0]))
    return {
        "permeability_m2": permeability,
        "pressure_gradient_pa_per_m": gradient,
        "nx": nx, "ny": ny,
        "h_m": 2.0 * HALF_HEIGHT / ny,
        "velocity_degree": velocity_degree,
        "n_velocity_dofs": int(len(u_sol.x.array)),
        "relative_l2_error": error_l2 / reference_l2,
        "peak_speed_numerical_um_per_s": peak * 1e6,
        "peak_speed_analytical_um_per_s": float(
            analytical_profile(np.array([0.0]), permeability, gradient)[0]) * 1e6,
        "screening_length_um": root_k * 1e6,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    calibrated = config.CALIBRATION_JSON
    default_k = config.K_VAL
    if calibrated.exists():
        default_k = float(json.loads(calibrated.read_text())["permeability_m2"])
    parser.add_argument("--k", type=float, default=default_k,
                        help="Operating-point permeability for the refinement study "
                             f"(default {default_k:.4e}, from lobule_calibration.json "
                             "when present)")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    report = {"half_height_m": HALF_HEIGHT, "length_m": LENGTH,
              "mu_pa_s": config.MU_VAL, "grad_div_gamma": config.GRAD_DIV_GAMMA,
              "provenance": config.provenance()}

    # size the mesh to the Brinkman layer, which varies 1000x here
    print("Regime sweep, mesh scaled to the Brinkman layer "
          "(Darcy-dominated -> Poiseuille limit):")
    print(f"  {'K (m^2)':>12s} {'sqrt(K) um':>11s} {'elem/layer':>11s} "
          f"{'peak num':>10s} {'peak exact':>11s} {'rel L2 err':>12s}")
    sweep = []
    for permeability in (1e-13, args.k, 1e-11, 1e-9, 1e-7):
        screening = math.sqrt(permeability)
        target_h = screening / ELEMENTS_PER_LAYER
        ny = int(min(MAX_NY, max(64, math.ceil(2.0 * HALF_HEIGHT / target_h))))
        row = solve_channel(permeability, nx=24, ny=ny)
        row["elements_per_layer"] = screening / row["h_m"]
        sweep.append(row)
        print(f"  {permeability:12.3e} {row['screening_length_um']:11.4f} "
              f"{row['elements_per_layer']:11.2f} "
              f"{row['peak_speed_numerical_um_per_s']:10.3f} "
              f"{row['peak_speed_analytical_um_per_s']:11.3f} "
              f"{row['relative_l2_error']:12.4e}")
    report["regime_sweep"] = sweep
    report["elements_per_layer_target"] = ELEMENTS_PER_LAYER

    print(f"\nMesh refinement at K = {args.k:.4e} m^2 "
          f"(P2 velocity: formal L2 rate is h^3):")
    print(f"  {'ny':>5s} {'h (um)':>9s} {'u-dofs':>9s} {'rel L2 err':>12s} {'order':>8s}")
    refinement, previous = [], None
    for ny in (16, 32, 64, 128):
        row = solve_channel(args.k, nx=12, ny=ny)
        order = ""
        if previous is not None:
            rate = math.log(previous["relative_l2_error"] / row["relative_l2_error"]) / math.log(2.0)
            row["observed_order"] = rate
            order = f"{rate:8.3f}"
        print(f"  {ny:5d} {row['h_m'] * 1e6:9.4f} {row['n_velocity_dofs']:9d} "
              f"{row['relative_l2_error']:12.4e} {order:>8s}")
        refinement.append(row)
        previous = row
    report["refinement"] = refinement

    orders = [r["observed_order"] for r in refinement if "observed_order" in r]
    resolved = [r for r in sweep if r["elements_per_layer"] >= ELEMENTS_PER_LAYER * 0.9]
    worst_resolved = max(r["relative_l2_error"] for r in resolved) if resolved else float("nan")
    worst_any = max(r["relative_l2_error"] for r in sweep)
    finest_order = orders[-1] if orders else None
    report.update({"max_relative_error_resolved": worst_resolved,
                   "max_relative_error_any": worst_any,
                   "mean_observed_order": float(np.mean(orders)) if orders else None,
                   "finest_observed_order": finest_order})

    print(f"\n  worst relative L2 error, layer resolved:  {worst_resolved:.4e} "
          f"({len(resolved)}/{len(sweep)} regimes)")
    print(f"  worst relative L2 error, any regime:     {worst_any:.4e}")
    if orders:
        print(f"  observed order at finest refinement:     {finest_order:.3f}  "
              f"(formal: 3.0)")
    
    passed = worst_resolved < 1e-3 and finest_order is not None and finest_order > 2.5
    report["gate_1_passed"] = bool(passed)
    print(f"\n  GATE 1 (code verification): {'PASS' if passed else 'FAIL'}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nJSON written to: {args.json}")


if __name__ == "__main__":
    main()
