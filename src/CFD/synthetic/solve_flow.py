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
from dolfinx import fem
from dolfinx.io import gmsh as gmshio
from dolfinx.fem.petsc import NonlinearProblem
from collections import namedtuple

import config

COMM = MPI.COMM_WORLD

Solution = namedtuple('Solution', 'u p domain cell_tags facet_tags')
ALL_CELL_TAGS = (config.TAG_CELL_PV_BRANCH, config.TAG_CELL_HA_BRANCH,
                 config.TAG_CELL_SINUSOID, config.TAG_CELL_CV,
                 config.TAG_CELL_PV_TRUNK, config.TAG_CELL_HA_TRUNK)


def assemble_scalar(expression):
    return float(COMM.allreduce(fem.assemble_scalar(fem.form(expression)), op=MPI.SUM))


def load_mesh():
    mesh_data = gmshio.read_from_msh(str(config.MSH_PATH), COMM, rank=0, gdim=2)
    domain = mesh_data.mesh
    domain.geometry.x[:] *= 1e-6  # micrometres -> metres
    return domain, mesh_data.cell_tags, mesh_data.facet_tags


def solve(permeability, q_total=None, portal_fraction=None, gamma=None, verbose=True,
          pin_point=None, velocity_degree=2):
    q_total = config.Q_TOTAL if q_total is None else q_total
    portal_fraction = (config.PORTAL_FLOW_FRACTION if portal_fraction is None
                       else portal_fraction)
    gamma = config.GRAD_DIV_GAMMA if gamma is None else gamma

    domain, cell_tags, facet_tags = load_mesh()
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

    dx = ufl.Measure("dx", domain=domain, subdomain_data=cell_tags)
    areas = {tag: assemble_scalar(1.0 * dx(tag)) for tag in ALL_CELL_TAGS}

    q_portal = portal_fraction * q_total
    q_artery = q_total - q_portal
    sources = {
        config.TAG_CELL_PV_TRUNK: q_portal / areas[config.TAG_CELL_PV_TRUNK],
        config.TAG_CELL_HA_TRUNK: q_artery / areas[config.TAG_CELL_HA_TRUNK],
        config.TAG_CELL_CV: -q_total / areas[config.TAG_CELL_CV],
    }

    DG0 = fem.functionspace(domain, ("DG", 0))
    rho = fem.Function(DG0)
    alpha = fem.Function(DG0)
    source = fem.Function(DG0)
    for tag in ALL_CELL_TAGS:
        rho.x.array[cell_tags.find(tag)] = config.RHO_VAL
    for tag, value in sources.items():
        source.x.array[cell_tags.find(tag)] = value
    # Brinkman drag in the bed only
    alpha.x.array[cell_tags.find(config.TAG_CELL_SINUSOID)] = config.MU_VAL / permeability

    mu = fem.Constant(domain, config.MU_VAL)
    grad_div_gamma = fem.Constant(domain, gamma)

    V, _ = W.sub(0).collapse()
    Q, Q_map = W.sub(1).collapse()

    # closed domain, so every boundary is wall
    bcs = [fem.dirichletbc(
        fem.Function(V),
        fem.locate_dofs_topological((W.sub(0), V), 1,
                                    facet_tags.find(config.TAG_FACET_WALL)), W.sub(0))]

    # pin one pressure DOF, then re-reference to the vein
    target = np.array(pin_point if pin_point is not None
                      else [config.CV_CENTER_X, config.CV_CENTER_Y]) * 1e-6
    owned = Q.dofmap.index_map.size_local
    pressure_coords = Q.tabulate_dof_coordinates()[:owned, :2]
    if owned:
        distances = np.linalg.norm(pressure_coords - target, axis=1)
        local_best = int(np.argmin(distances))
        local_distance = float(distances[local_best])
    else:
        local_best, local_distance = -1, float("inf")
    _, owner = COMM.allreduce((local_distance, COMM.rank), op=MPI.MINLOC)
    parent_pressure_dofs = np.asarray(Q_map, dtype=np.int32).reshape(-1)
    pin_dofs = (np.array([parent_pressure_dofs[local_best]], dtype=np.int32)
                if COMM.rank == owner else np.array([], dtype=np.int32))
    bcs.append(fem.dirichletbc(PETSc.ScalarType(0.0), pin_dofs, W.sub(1)))

    F = (
        rho * ufl.dot(ufl.grad(u) * u, v) * ufl.dx
        + mu * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
        - p * ufl.div(v) * ufl.dx
        + q * (ufl.div(u) - source) * ufl.dx
        + alpha * ufl.dot(u, v) * ufl.dx
        + grad_div_gamma * (ufl.div(u) - source) * ufl.div(v) * ufl.dx
    )

    problem = NonlinearProblem(
        F, w, bcs=bcs, J=ufl.derivative(F, w),
        petsc_options={
            "ksp_type": "preonly", "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            "snes_rtol": 1e-10, "snes_atol": 1e-14, "snes_max_it": 50,
            "snes_error_if_not_converged": True,
        },
        petsc_options_prefix="lobule_",
    )
    problem.solve()

    velocity_out = fem.functionspace(
        domain, ("Lagrange", velocity_degree, (domain.geometry.dim,)))
    pressure_out = fem.functionspace(domain, ("Lagrange", velocity_degree - 1))
    u_sol = fem.Function(velocity_out)
    u_sol.interpolate(w.sub(0))
    p_sol = fem.Function(pressure_out)
    p_sol.interpolate(w.sub(1))
    p_cv_mean = assemble_scalar(p_sol * dx(config.TAG_CELL_CV)) / areas[config.TAG_CELL_CV]
    p_sol.x.array[:] -= p_cv_mean

    def region_mean_pressure(tags):
        total = sum(assemble_scalar(p_sol * dx(tag)) for tag in tags)
        return total / sum(areas[tag] for tag in tags)

    def region_rms_speed(tags):
        total = sum(assemble_scalar(ufl.dot(u_sol, u_sol) * dx(tag)) for tag in tags)
        return math.sqrt(total / sum(areas[tag] for tag in tags))

    def region_mean_speed(tags):
        total = sum(assemble_scalar(ufl.sqrt(ufl.dot(u_sol, u_sol)) * dx(tag))
                    for tag in tags)
        return total / sum(areas[tag] for tag in tags)

    subdomains = config.XPINN_SUBDOMAINS
    total_area = assemble_scalar(1.0 * ufl.dx(domain=domain))
    gradient_pa = (region_mean_pressure(subdomains["portal"])
                   - region_mean_pressure(subdomains["central"]))

    recovered = {name: assemble_scalar(ufl.div(u_sol) * dx(tag))
                 for name, tag in (("portal", config.TAG_CELL_PV_TRUNK),
                                   ("artery", config.TAG_CELL_HA_TRUNK),
                                   ("central", config.TAG_CELL_CV))}
    result = {
        "permeability_m2": permeability,
        "q_total_m2_per_s": q_total,
        "portal_flow_fraction": portal_fraction,
        "n_nodes": int(domain.geometry.x.shape[0]),
        "n_velocity_dofs": int(len(u_sol.x.array)),
        "velocity_degree": velocity_degree,
        "portal_to_central_pa": gradient_pa,
        "portal_to_central_mmhg": gradient_pa * config.MMHG_PER_PA,
        "artery_to_central_pa": (region_mean_pressure(subdomains["artery"])
                                 - region_mean_pressure(subdomains["central"])),
        "sinusoidal_bed_pa": (region_mean_pressure(subdomains["sinusoid"])
                              - region_mean_pressure(subdomains["central"])),
        "mean_speed_sinusoid_um_per_s": region_mean_speed(subdomains["sinusoid"]) * 1e6,
        "rms_speed_sinusoid_um_per_s": region_rms_speed(subdomains["sinusoid"]) * 1e6,
        "rms_speed_portal_branch_um_per_s": region_rms_speed(
            (config.TAG_CELL_PV_BRANCH,)) * 1e6,
        "rms_speed_artery_branch_um_per_s": region_rms_speed(
            (config.TAG_CELL_HA_BRANCH,)) * 1e6,
        "rms_speed_central_um_per_s": region_rms_speed(subdomains["central"]) * 1e6,
        "peak_speed_um_per_s": float(np.max(np.linalg.norm(
            u_sol.x.array.reshape(-1, 2), axis=1))) * 1e6,
        "continuity_residual_per_s": math.sqrt(
            assemble_scalar((ufl.div(u_sol) - source) ** 2 * ufl.dx) / total_area),
        "source_terms_per_s": {str(tag): value for tag, value in sources.items()},
        "prescribed_flow": {"portal": q_portal, "artery": q_artery, "central": -q_total},
        "recovered_flow": recovered,
        "areas_m2": {str(tag): value for tag, value in areas.items()},
    }
    if verbose:
        print(f"  K={permeability:.4e} m^2 -> portal-central "
              f"{result['portal_to_central_mmhg']:7.3f} mmHg, "
              f"sinusoid mean {result['mean_speed_sinusoid_um_per_s']:6.1f} um/s, "
              f"continuity residual {result['continuity_residual_per_s']:.2e} 1/s")
    return result, Solution(u_sol, p_sol, domain, cell_tags, facet_tags)


def calibrate_permeability(target_pa=None, tolerance=0.005, max_iterations=10):
    target_pa = (config.PORTAL_CENTRAL_GRADIENT_TARGET_PA if target_pa is None
                 else target_pa)
    permeability = config.K_VAL
    history = []
    for iteration in range(max_iterations):
        result, _ = solve(permeability)
        history.append({"iteration": iteration, "permeability_m2": permeability,
                        "portal_to_central_pa": result["portal_to_central_pa"],
                        "portal_to_central_mmhg": result["portal_to_central_mmhg"]})
        gradient = result["portal_to_central_pa"]
        if abs(gradient - target_pa) / target_pa < tolerance:
            return permeability, result, history

        permeability *= gradient / target_pa
    solved = history[-1]["permeability_m2"]
    print(f"  WARNING: calibration did not reach {tolerance:.1%} of the target in "
          f"{max_iterations} iterations; last gradient "
          f"{history[-1]['portal_to_central_pa']:.2f} Pa against {target_pa:.2f} Pa. "
          f"Returning the last solved K = {solved:.6e} m^2.")
    return solved, result, history


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibrate-k", action="store_true")
    parser.add_argument("--k", type=float, default=None)
    parser.add_argument("--target-mmhg", type=float, default=None)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    if args.calibrate_k:
        target_pa = (args.target_mmhg / config.MMHG_PER_PA if args.target_mmhg
                     else config.PORTAL_CENTRAL_GRADIENT_TARGET_PA)
        print(f"Calibrating K for a portal-central gradient of "
              f"{target_pa * config.MMHG_PER_PA:.2f} mmHg ({target_pa:.1f} Pa)")
        permeability, result, history = calibrate_permeability(target_pa)
        result["calibration_history"] = history
        print(f"\nCalibrated K = {permeability:.4e} m^2 "
              f"(sqrt(K) = {math.sqrt(permeability) * 1e6:.3f} um)")
    else:
        result, _ = solve(args.k if args.k else config.K_VAL)

    print("\n--- Top-down lobule ---")
    for key in ("portal_to_central_mmhg", "mean_speed_sinusoid_um_per_s",
                "rms_speed_sinusoid_um_per_s", "rms_speed_portal_branch_um_per_s",
                "rms_speed_artery_branch_um_per_s", "rms_speed_central_um_per_s",
                "peak_speed_um_per_s", "continuity_residual_per_s"):
        print(f"  {key:36s} {result[key]:14.6g}")
    print("  prescribed vs recovered flow (m^2/s):")
    for name, value in result["prescribed_flow"].items():
        print(f"    {name:9s} prescribed={value:+.6e}  "
              f"recovered={result['recovered_flow'][name]:+.6e}")

    if args.json:
        result["provenance"] = config.provenance()
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")
        print(f"\nJSON written to: {args.json}")


if __name__ == "__main__":
    main()
