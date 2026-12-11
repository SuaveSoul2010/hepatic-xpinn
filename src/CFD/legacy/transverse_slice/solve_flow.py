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
import dolfinx.mesh as dmesh

import config
from lobule_gmsh import TAG_DOMAIN_PV, TAG_DOMAIN_HA, TAG_DOMAIN_SIN, TAG_DOMAIN_CV

COMM = MPI.COMM_WORLD


def assemble_scalar(expression):
    return float(COMM.allreduce(fem.assemble_scalar(fem.form(expression)), op=MPI.SUM))


def load_slice_mesh():
    mesh_data = gmshio.read_from_msh(str(config.SLICE_MSH_PATH), COMM, rank=0, gdim=2)
    domain = mesh_data.mesh
    domain.geometry.x[:] *= 1e-6  # micrometres -> metres
    return domain, mesh_data.cell_tags, mesh_data.facet_tags


def solve_slice(permeability, q_total=None, portal_fraction=None, gamma=None,
                verbose=True):
    q_total = config.SLICE_Q_TOTAL if q_total is None else q_total
    portal_fraction = (config.SLICE_PORTAL_FLOW_FRACTION if portal_fraction is None
                       else portal_fraction)
    gamma = config.GRAD_DIV_GAMMA if gamma is None else gamma

    domain, cell_tags, _ = load_slice_mesh()
    cell_type = domain.topology.cell_name()
    W = fem.functionspace(
        domain,
        basix.ufl.mixed_element([
            basix.ufl.element("Lagrange", cell_type, 2, shape=(domain.geometry.dim,)),
            basix.ufl.element("Lagrange", cell_type, 1),
        ]),
    )
    w = fem.Function(W)
    u, p = ufl.split(w)
    v, q = ufl.TestFunctions(W)

    dx = ufl.Measure("dx", domain=domain, subdomain_data=cell_tags)
    areas = {tag: assemble_scalar(1.0 * dx(tag))
             for tag in (TAG_DOMAIN_PV, TAG_DOMAIN_HA, TAG_DOMAIN_SIN, TAG_DOMAIN_CV)}

    q_portal = portal_fraction * q_total
    q_artery = q_total - q_portal
    sources = {
        TAG_DOMAIN_PV: q_portal / areas[TAG_DOMAIN_PV],
        TAG_DOMAIN_HA: q_artery / areas[TAG_DOMAIN_HA],
        TAG_DOMAIN_SIN: 0.0,
        TAG_DOMAIN_CV: -q_total / areas[TAG_DOMAIN_CV],
    }

    DG0 = fem.functionspace(domain, ("DG", 0))
    rho = fem.Function(DG0)
    alpha = fem.Function(DG0)
    source = fem.Function(DG0)
    for tag, value in sources.items():
        cells = cell_tags.find(tag)
        rho.x.array[cells] = config.RHO_VAL
        source.x.array[cells] = value
    # Brinkman drag in the bed only
    alpha.x.array[cell_tags.find(TAG_DOMAIN_SIN)] = config.MU_VAL / permeability

    mu = fem.Constant(domain, config.MU_VAL)
    grad_div_gamma = fem.Constant(domain, gamma)

    V, V_map = W.sub(0).collapse()
    Q, Q_map = W.sub(1).collapse()

    # no-flux symmetry on the slice boundary
    length_m = config.SLICE_DOMAIN_L * 1e-6
    height_m = config.SLICE_DOMAIN_H * 1e-6
    tol = 1e-12

    def on_vertical(x):
        return np.isclose(x[0], 0.0, atol=tol) | np.isclose(x[0], length_m, atol=tol)

    def on_horizontal(x):
        return (np.isclose(x[1], -height_m / 2.0, atol=tol)
                | np.isclose(x[1], height_m / 2.0, atol=tol))

    bcs = []
    for component, locator in ((0, on_vertical), (1, on_horizontal)):
        sub = W.sub(0).sub(component)
        space, _ = sub.collapse()
        facets = dmesh.locate_entities_boundary(domain, 1, locator)
        dofs = fem.locate_dofs_topological((sub, space), 1, facets)
        bcs.append(fem.dirichletbc(fem.Function(space), dofs, sub))

    # pin one pressure DOF, shift after solving
    pressure_coords = Q.tabulate_dof_coordinates()[:, :2]
    cv_centre = np.array(config.SLICE_CV_CENTER) * 1e-6
    pin_local = int(np.argmin(np.linalg.norm(pressure_coords - cv_centre, axis=1)))
    # collapse() returns the parent dofs as a nested list
    parent_pressure_dofs = np.asarray(Q_map, dtype=np.int32).reshape(-1)
    pin_dof = np.array([parent_pressure_dofs[pin_local]], dtype=np.int32)
    bcs.append(fem.dirichletbc(PETSc.ScalarType(0.0), pin_dof, W.sub(1)))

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
        petsc_options_prefix="slice_",
    )
    problem.solve()

    u_sol = w.sub(0).collapse()
    p_sol = w.sub(1).collapse()

    # mean central-vein pressure is zero
    p_cv_mean = assemble_scalar(p_sol * dx(TAG_DOMAIN_CV)) / areas[TAG_DOMAIN_CV]
    p_sol.x.array[:] -= p_cv_mean

    def mean_pressure(tag):
        return assemble_scalar(p_sol * dx(tag)) / areas[tag]

    def rms_speed(tag):
        return math.sqrt(assemble_scalar(ufl.dot(u_sol, u_sol) * dx(tag)) / areas[tag])

    # div u = s only holds weakly, so this is a consistency check
    total_area = sum(areas.values())
    continuity_residual = math.sqrt(
        assemble_scalar((ufl.div(u_sol) - source) ** 2 * ufl.dx) / total_area)
    recovered = {name: assemble_scalar(ufl.div(u_sol) * dx(tag))
                 for name, tag in (("portal", TAG_DOMAIN_PV), ("artery", TAG_DOMAIN_HA),
                                   ("central", TAG_DOMAIN_CV))}

    # central vein is the zero reference, so each mean is already a gradient
    portal_central_pa = mean_pressure(TAG_DOMAIN_PV)
    sinusoidal_bed_pa = mean_pressure(TAG_DOMAIN_SIN)
    result = {
        "permeability_m2": permeability,
        "q_total_m2_per_s": q_total,
        "portal_flow_fraction": portal_fraction,
        "n_nodes": int(domain.geometry.x.shape[0]),
        "n_velocity_dofs": int(len(u_sol.x.array)),
        "portal_to_central_pa": portal_central_pa,
        "portal_to_central_mmhg": portal_central_pa * config.MMHG_PER_PA,
        "sinusoidal_bed_pa": sinusoidal_bed_pa,
        "sinusoidal_bed_mmhg": sinusoidal_bed_pa * config.MMHG_PER_PA,
        "artery_to_central_pa": mean_pressure(TAG_DOMAIN_HA),
        "artery_to_central_mmhg": mean_pressure(TAG_DOMAIN_HA) * config.MMHG_PER_PA,
        "rms_speed_sinusoid_um_per_s": rms_speed(TAG_DOMAIN_SIN) * 1e6,
        "rms_speed_portal_um_per_s": rms_speed(TAG_DOMAIN_PV) * 1e6,
        "rms_speed_artery_um_per_s": rms_speed(TAG_DOMAIN_HA) * 1e6,
        "rms_speed_central_um_per_s": rms_speed(TAG_DOMAIN_CV) * 1e6,
        "peak_speed_um_per_s": float(np.max(np.linalg.norm(
            u_sol.x.array.reshape(-1, 2), axis=1))) * 1e6,
        "continuity_residual_per_s": continuity_residual,
        "prescribed_flow": {"portal": q_portal, "artery": q_artery, "central": -q_total},
        "recovered_flow": recovered,
        "areas_m2": {str(tag): value for tag, value in areas.items()},
    }
    if verbose:
        print(f"  K={permeability:.4e} m^2 -> portal-central "
              f"{result['portal_to_central_mmhg']:7.3f} mmHg, "
              f"sinusoid {result['rms_speed_sinusoid_um_per_s']:8.1f} um/s, "
              f"continuity residual {continuity_residual:.3e} 1/s")
    return result, (u_sol, p_sol)


def calibrate_permeability(target_pa=None, tolerance=0.01, max_iterations=8):
    target_pa = (config.PORTAL_CENTRAL_GRADIENT_TARGET_PA if target_pa is None
                 else target_pa)
    permeability = config.K_VAL
    history = []
    for iteration in range(max_iterations):
        result, _ = solve_slice(permeability)
        history.append({"iteration": iteration, "permeability_m2": permeability,
                        "portal_to_central_pa": result["portal_to_central_pa"],
                        "portal_to_central_mmhg": result["portal_to_central_mmhg"]})
        relative_error = abs(result["portal_to_central_pa"] - target_pa) / target_pa
        if relative_error < tolerance:
            return permeability, result, history
        permeability *= result["portal_to_central_pa"] / target_pa
    return permeability, result, history


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibrate-k", action="store_true",
                        help="Iterate on permeability until the portal-central "
                             "gradient matches the target")
    parser.add_argument("--k", type=float, default=None, help="Permeability override (m^2)")
    parser.add_argument("--target-mmhg", type=float, default=None,
                        help="Portal-to-central gradient calibration target in mmHg")
    parser.add_argument("--json", type=Path, help="Write the result to this path")
    args = parser.parse_args()

    if args.calibrate_k:
        target_pa = (args.target_mmhg / config.MMHG_PER_PA if args.target_mmhg
                     else config.PORTAL_CENTRAL_GRADIENT_TARGET_PA)
        print(f"Calibrating K for a portal-central gradient of "
              f"{target_pa * config.MMHG_PER_PA:.2f} mmHg "
              f"({target_pa:.1f} Pa), starting from K={config.K_VAL:.3e} m^2")
        permeability, result, history = calibrate_permeability(target_pa)
        result["calibration_history"] = history
        result["calibration_target_pa"] = target_pa
        print(f"\nCalibrated K = {permeability:.4e} m^2 "
              f"(Brinkman screening length sqrt(K) = {math.sqrt(permeability) * 1e6:.3f} um)")
    else:
        result, _ = solve_slice(args.k if args.k else config.K_VAL)

    print("\n--- Slice model ---")
    for key in ("portal_to_central_mmhg", "sinusoidal_bed_mmhg", "artery_to_central_mmhg",
                "rms_speed_sinusoid_um_per_s", "rms_speed_portal_um_per_s",
                "rms_speed_artery_um_per_s", "rms_speed_central_um_per_s",
                "peak_speed_um_per_s", "continuity_residual_per_s"):
        print(f"  {key:34s} {result[key]:14.6f}")
    print("  prescribed vs recovered flow (m^2/s):")
    for name, value in result["prescribed_flow"].items():
        print(f"    {name:9s} prescribed={value:+.6e}  recovered={result['recovered_flow'][name]:+.6e}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")
        print(f"\nJSON written to: {args.json}")


if __name__ == "__main__":
    main()
