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

import config
from lobule_gmsh_yjunction import (TAG_DOMAIN_PV, TAG_DOMAIN_HA,
                                   TAG_DOMAIN_SIN, TAG_DOMAIN_CV)

COMM = MPI.COMM_WORLD


def assemble_scalar(expression):
    return float(COMM.allreduce(fem.assemble_scalar(fem.form(expression)), op=MPI.SUM))


def load_mesh():
    mesh_data = gmshio.read_from_msh(str(config.MSH_PATH), COMM, rank=0, gdim=2)
    domain = mesh_data.mesh
    domain.geometry.x[:] *= 1e-6  # micrometres -> metres
    return domain, mesh_data.cell_tags, mesh_data.facet_tags


def parabolic_profile(space, centre_y_um, diameter_um, mean_speed):
    centre = centre_y_um * 1e-6
    half_width = diameter_um * 1e-6 / 2.0
    peak = 1.5 * mean_speed  # plane-channel mean is 2/3 of the peak

    def values(x):
        shape = np.zeros((2, x.shape[1]), dtype=PETSc.ScalarType)
        normalised = (x[1] - centre) / half_width
        shape[0, :] = peak * np.maximum(0.0, 1.0 - normalised ** 2)
        return shape

    function = fem.Function(space)
    function.interpolate(values)
    return function


def solve(permeability, q_total=None, portal_fraction=None, gamma=None, verbose=True):
    q_total = config.Q_TOTAL if q_total is None else q_total
    portal_fraction = (config.PORTAL_FLOW_FRACTION if portal_fraction is None
                       else portal_fraction)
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
    u, p = ufl.split(w)
    v, q = ufl.TestFunctions(W)

    dx = ufl.Measure("dx", domain=domain, subdomain_data=cell_tags)
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    normal = ufl.FacetNormal(domain)
    areas = {tag: assemble_scalar(1.0 * dx(tag))
             for tag in (TAG_DOMAIN_PV, TAG_DOMAIN_HA, TAG_DOMAIN_SIN, TAG_DOMAIN_CV)}

    DG0 = fem.functionspace(domain, ("DG", 0))
    rho = fem.Function(DG0)
    alpha = fem.Function(DG0)
    for tag in (TAG_DOMAIN_PV, TAG_DOMAIN_HA, TAG_DOMAIN_SIN, TAG_DOMAIN_CV):
        rho.x.array[cell_tags.find(tag)] = config.RHO_VAL
    # Brinkman drag in the bed only
    alpha.x.array[cell_tags.find(TAG_DOMAIN_SIN)] = config.MU_VAL / permeability

    mu = fem.Constant(domain, config.MU_VAL)
    grad_div_gamma = fem.Constant(domain, gamma)

    V, _ = W.sub(0).collapse()
    q_portal = portal_fraction * q_total
    q_artery = q_total - q_portal
    u_portal = q_portal / (config.PORTAL_D * 1e-6)
    u_artery = q_artery / (config.ARTERY_D * 1e-6)

    bcs = [
        fem.dirichletbc(
            parabolic_profile(V, config.PORTAL_Y, config.PORTAL_D, u_portal),
            fem.locate_dofs_topological((W.sub(0), V), 1,
                                        facet_tags.find(config.TAG_FACET_PV)), W.sub(0)),
        fem.dirichletbc(
            parabolic_profile(V, config.ARTERY_Y, config.ARTERY_D, u_artery),
            fem.locate_dofs_topological((W.sub(0), V), 1,
                                        facet_tags.find(config.TAG_FACET_HA)), W.sub(0)),
        fem.dirichletbc(
            fem.Function(V),
            fem.locate_dofs_topological((W.sub(0), V), 1,
                                        facet_tags.find(config.TAG_FACET_WALL)), W.sub(0)),
    ]

    # zero traction at the outlet fixes the pressure level
    F = (
        rho * ufl.dot(ufl.grad(u) * u, v) * ufl.dx
        + mu * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
        - p * ufl.div(v) * ufl.dx + q * ufl.div(u) * ufl.dx
        + alpha * ufl.dot(u, v) * ufl.dx
        + grad_div_gamma * ufl.div(u) * ufl.div(v) * ufl.dx
    )

    problem = NonlinearProblem(
        F, w, bcs=bcs, J=ufl.derivative(F, w),
        petsc_options={
            "ksp_type": "preonly", "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            "snes_rtol": 1e-10, "snes_atol": 1e-14, "snes_max_it": 50,
            "snes_error_if_not_converged": True,
        },
        petsc_options_prefix="yj_",
    )
    problem.solve()

    u_sol = w.sub(0).collapse()
    p_sol = w.sub(1).collapse()

    tags = {"portal": config.TAG_FACET_PV, "artery": config.TAG_FACET_HA,
            "outlet": config.TAG_FACET_CV, "wall": config.TAG_FACET_WALL}
    lengths = {name: assemble_scalar(1.0 * ds(tag)) for name, tag in tags.items()}
    outward = {name: assemble_scalar(ufl.dot(u_sol, normal) * ds(tag))
               for name, tag in tags.items()}
    q_in = -(outward["portal"] + outward["artery"])
    q_out = outward["outlet"]

    def mean_pressure(tag):
        return assemble_scalar(p_sol * dx(tag)) / areas[tag]

    def rms_speed(tag):
        return math.sqrt(assemble_scalar(ufl.dot(u_sol, u_sol) * dx(tag)) / areas[tag])

    def facet_mean_pressure(name):
        return assemble_scalar(p_sol * ds(tags[name])) / lengths[name]

    total_area = assemble_scalar(1.0 * ufl.dx(domain=domain))
    gradient_pa = mean_pressure(TAG_DOMAIN_PV) - mean_pressure(TAG_DOMAIN_CV)
    result = {
        "permeability_m2": permeability,
        "q_total_m2_per_s": q_total,
        "portal_flow_fraction": portal_fraction,
        "n_nodes": int(domain.geometry.x.shape[0]),
        "n_velocity_dofs": int(len(u_sol.x.array)),
        "portal_to_central_pa": gradient_pa,
        "portal_to_central_mmhg": gradient_pa * config.MMHG_PER_PA,
        "artery_to_central_pa": mean_pressure(TAG_DOMAIN_HA) - mean_pressure(TAG_DOMAIN_CV),
        "artery_to_central_mmhg": (mean_pressure(TAG_DOMAIN_HA)
                                   - mean_pressure(TAG_DOMAIN_CV)) * config.MMHG_PER_PA,
        "sinusoidal_bed_pa": mean_pressure(TAG_DOMAIN_SIN) - mean_pressure(TAG_DOMAIN_CV),
        "outlet_facet_pressure_pa": facet_mean_pressure("outlet"),
        "rms_speed_sinusoid_um_per_s": rms_speed(TAG_DOMAIN_SIN) * 1e6,
        "rms_speed_portal_um_per_s": rms_speed(TAG_DOMAIN_PV) * 1e6,
        "rms_speed_artery_um_per_s": rms_speed(TAG_DOMAIN_HA) * 1e6,
        "rms_speed_central_um_per_s": rms_speed(TAG_DOMAIN_CV) * 1e6,
        "peak_speed_um_per_s": float(np.max(np.linalg.norm(
            u_sol.x.array.reshape(-1, 2), axis=1))) * 1e6,
        "divergence_l2_per_s": math.sqrt(
            assemble_scalar(ufl.div(u_sol) ** 2 * ufl.dx(domain=domain)) / total_area),
        "relative_mass_imbalance": abs(q_in - q_out) / max(abs(q_in), abs(q_out), 1e-30),
        "prescribed_flow": {"portal": q_portal, "artery": q_artery, "total": q_total},
        "recovered_flow": {"portal": -outward["portal"], "artery": -outward["artery"],
                           "outlet": q_out},
        "wall_normal_flux_m2_per_s": outward["wall"],
        "areas_m2": {str(tag): value for tag, value in areas.items()},
    }
    if verbose:
        print(f"  K={permeability:.4e} m^2 -> portal-central "
              f"{result['portal_to_central_mmhg']:7.3f} mmHg, "
              f"sinusoid {result['rms_speed_sinusoid_um_per_s']:7.1f} um/s, "
              f"mass imbalance {result['relative_mass_imbalance']:.2e}")
    return result, (u_sol, p_sol)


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
    return permeability, result, history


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
        result["calibration_target_pa"] = target_pa
        print(f"\nCalibrated K = {permeability:.4e} m^2 "
              f"(sqrt(K) = {math.sqrt(permeability) * 1e6:.3f} um)")
    else:
        result, _ = solve(args.k if args.k else config.K_VAL)

    print("\n--- Y-junction lobule ---")
    for key in ("portal_to_central_mmhg", "artery_to_central_mmhg",
                "rms_speed_portal_um_per_s", "rms_speed_artery_um_per_s",
                "rms_speed_sinusoid_um_per_s", "rms_speed_central_um_per_s",
                "peak_speed_um_per_s", "divergence_l2_per_s", "relative_mass_imbalance"):
        print(f"  {key:34s} {result[key]:14.6g}")
    print("  prescribed vs recovered flow (m^2/s):")
    for name in ("portal", "artery"):
        print(f"    {name:8s} prescribed={result['prescribed_flow'][name]:+.6e}  "
              f"recovered={result['recovered_flow'][name]:+.6e}")
    print(f"    outlet   prescribed={result['prescribed_flow']['total']:+.6e}  "
          f"recovered={result['recovered_flow']['outlet']:+.6e}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")
        print(f"\nJSON written to: {args.json}")


if __name__ == "__main__":
    main()
