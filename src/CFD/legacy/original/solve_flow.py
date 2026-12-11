import numpy as np
import h5py
import ufl
import basix.ufl
from petsc4py import PETSc
from mpi4py import MPI
from dolfinx import fem, io, plot
from dolfinx.io import gmsh as gmshio
from dolfinx.fem.petsc import NonlinearProblem
import pyvista as pv

import config

print("Step 1: Starting Calibrated CFD Flow Simulation")

# Mesh and function spaces
mesh_data = gmshio.read_from_msh(str(config.MSH_PATH), MPI.COMM_WORLD, rank=0, gdim=2)
domain = mesh_data.mesh
domain.geometry.x[:] *= 1e-6  # micrometers to meters
cell_tags = mesh_data.cell_tags
facet_tags = mesh_data.facet_tags

cell_type = domain.topology.cell_name()
v_element = basix.ufl.element("Lagrange", cell_type, 2, shape=(domain.geometry.dim,))
p_element = basix.ufl.element("Lagrange", cell_type, 1)
W = fem.functionspace(domain, basix.ufl.mixed_element([v_element, p_element]))

w = fem.Function(W)
u, p = ufl.split(w)
w_n = fem.Function(W)
u_n, _ = ufl.split(w_n)
v, q = ufl.TestFunctions(W)

# Material parameters
dt = fem.Constant(domain, config.DT_VAL)
mu = fem.Constant(domain, config.MU_VAL)
DG0 = fem.functionspace(domain, ("DG", 0))

rho = fem.Function(DG0)
beta = fem.Function(DG0)
alpha = fem.Function(DG0)

for tag in config.TAG_VESSELS + [config.TAG_SINUSOID]:
    rho.x.array[cell_tags.find(tag)] = config.RHO_VAL
    beta.x.array[cell_tags.find(tag)] = 1.0

# porous drag alpha = mu / K
alpha.x.array[cell_tags.find(config.TAG_SINUSOID)] = config.MU_VAL / config.K_VAL
grad_div_gamma = fem.Constant(domain, config.GRAD_DIV_GAMMA)

# Boundary conditions
V, _ = W.sub(0).collapse()
Q, _ = W.sub(1).collapse()

def uniform_axial_inlet_velocity(speed):
    inlet_velocity = fem.Function(V)

    def values_at_points(x):
        values = np.zeros((domain.geometry.dim, x.shape[1]), dtype=PETSc.ScalarType)
        values[0, :] = speed
        return values

    inlet_velocity.interpolate(values_at_points)
    return inlet_velocity


u_ha_inlet = uniform_axial_inlet_velocity(config.U_HA_VAL)
u_pv_inlet = uniform_axial_inlet_velocity(config.U_PV_VAL)
u_zero = fem.Function(V)
p_cv_outlet = fem.Constant(domain, PETSc.ScalarType(0.0))

def get_p_cardiac(t):
    return config.P_MEAN + config.P_AMP * np.sin(2 * np.pi * config.FREQ * t)

bcs = [
    fem.dirichletbc(u_ha_inlet, fem.locate_dofs_topological((W.sub(0), V), 1, facet_tags.find(config.TAG_FACET_HA)), W.sub(0)),
    fem.dirichletbc(u_pv_inlet, fem.locate_dofs_topological((W.sub(0), V), 1, facet_tags.find(config.TAG_FACET_PV)), W.sub(0)),
    fem.dirichletbc(u_zero, fem.locate_dofs_topological((W.sub(0), V), 1, facet_tags.find(config.TAG_FACET_WALL)), W.sub(0)),
]

# boundary measure for the outlet traction and flux diagnostics
ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
normal = ufl.FacetNormal(domain)

# Variational form and solver
F = (
    rho * beta * ufl.dot((u - u_n) / dt, v) * ufl.dx
    + rho * beta * ufl.dot(ufl.grad(u) * u, v) * ufl.dx
    + mu * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    - p * ufl.div(v) * ufl.dx + q * ufl.div(u) * ufl.dx
    + alpha * ufl.dot(u, v) * ufl.dx
    + p_cv_outlet * ufl.dot(v, normal) * ds(config.TAG_FACET_CV)
    + grad_div_gamma * ufl.div(u) * ufl.div(v) * ufl.dx
)

problem = NonlinearProblem(
    F, w, bcs=bcs, J=ufl.derivative(F, w),
    petsc_options={
        "ksp_type": "preonly", "pc_type": "lu", 
        "pc_factor_mat_solver_type": "mumps",
        "snes_rtol": 1e-6, "snes_max_it": 50,
        "snes_error_if_not_converged": True
    },
    petsc_options_prefix="solve_flow_"
)

# Time loop
num_steps = int(config.T_MAX / config.DT_VAL)
time_history = []
# P1 is for visualization only, labels come from the P2 field
velocity_history = []
pressure_history = []
cache_coords = None
native_p2_cache_path = config.OUTPUT_DIR / "native_p2_velocity_cache.h5"
native_p2_file = None
native_p2_velocity = None
native_p2_time = None
portal_flux_history = []
artery_flux_history = []
outlet_flux_history = []
mass_error_history = []
divergence_history = []
portal_bc_rmse_history = []
artery_bc_rmse_history = []
wall_bc_rmse_history = []

print(
    f"Running simulation for {num_steps} steps (dt={config.DT_VAL}s, "
    f"grad-div γ={config.GRAD_DIV_GAMMA}, Total Time: {config.T_MAX:.2f}s)..."
)

t = 0.0
tags = {"portal": config.TAG_FACET_PV, "artery": config.TAG_FACET_HA,
        "outlet": config.TAG_FACET_CV, "wall": config.TAG_FACET_WALL}

def assemble_scalar(expr):
    return float(MPI.COMM_WORLD.allreduce(fem.assemble_scalar(fem.form(expr)), op=MPI.SUM))


boundary_lengths = {name: assemble_scalar(1.0 * ds(tag)) for name, tag in tags.items()}


def boundary_rmse(field, target, tag):
    return np.sqrt(
        assemble_scalar(ufl.inner(field - target, field - target) * ds(tags[tag]))
        / boundary_lengths[tag]
    )

for step in range(num_steps):
    t += config.DT_VAL
    p_cv_outlet.value = get_p_cardiac(t)
    problem.solve()
    w_n.x.array[:] = w.x.array[:]
    
    u_sol = w.sub(0).collapse()
    p_sol = w.sub(1).collapse()
    # flux and divergence diagnostics
    outward_flux = {name: assemble_scalar(ufl.dot(u_sol, normal) * ds(tag)) for name, tag in tags.items()}
    portal_inflow_rt, artery_inflow_rt = -outward_flux["portal"], -outward_flux["artery"]
    outlet_flow_rt = outward_flux["outlet"]
    mass_err_rt = abs((portal_inflow_rt + artery_inflow_rt) - outlet_flow_rt) / max(abs(portal_inflow_rt + artery_inflow_rt), abs(outlet_flow_rt), 1e-30)
    div_l2_rt = np.sqrt(
        assemble_scalar(ufl.div(u_sol) ** 2 * ufl.dx(domain=domain))
        / assemble_scalar(1.0 * ufl.dx(domain=domain))
    )
    portal_bc_rmse_rt = boundary_rmse(
        u_sol, ufl.as_vector((config.U_PV_VAL, 0.0)), "portal"
    )
    artery_bc_rmse_rt = boundary_rmse(
        u_sol, ufl.as_vector((config.U_HA_VAL, 0.0)), "artery"
    )
    wall_bc_rmse_rt = boundary_rmse(
        u_sol, ufl.as_vector((0.0, 0.0)), "wall"
    )
    
    # save once transients settle
    if t >= config.T_TRANSIENT:
        time_history.append(t)
        portal_flux_history.append(portal_inflow_rt)
        artery_flux_history.append(artery_inflow_rt)
        outlet_flux_history.append(outlet_flow_rt)
        mass_error_history.append(mass_err_rt)
        divergence_history.append(div_l2_rt)
        portal_bc_rmse_history.append(portal_bc_rmse_rt)
        artery_bc_rmse_history.append(artery_bc_rmse_rt)
        wall_bc_rmse_history.append(wall_bc_rmse_rt)
        # stream P2 snapshots to HDF5, they're too large to keep in memory
        if native_p2_file is None:
            native_p2_file = h5py.File(native_p2_cache_path, "w")
            native_p2_file.attrs["cache_format_version"] = config.CACHE_FORMAT_VERSION
            native_p2_file.attrs["mesh_path"] = str(config.MSH_PATH)
            native_p2_file.attrs["field"] = "native P2 vector velocity coefficients"
            native_p2_file.create_dataset(
                "dof_coords", data=u_sol.function_space.tabulate_dof_coordinates()[:, :2],
            )
            native_p2_time = native_p2_file.create_dataset(
                "time", shape=(0,), maxshape=(None,), chunks=(1,), dtype=np.float64,
            )
            native_p2_velocity = native_p2_file.create_dataset(
                "velocity", shape=(0, len(u_sol.x.array)), maxshape=(None, len(u_sol.x.array)),
                chunks=(1, len(u_sol.x.array)), compression="gzip", compression_opts=4,
                dtype=np.float64,
            )
        saved_index = len(time_history) - 1
        native_p2_time.resize((saved_index + 1,))
        native_p2_velocity.resize((saved_index + 1, native_p2_velocity.shape[1]))
        native_p2_time[saved_index] = t
        native_p2_velocity[saved_index, :] = u_sol.x.array
        # P1 nodal values
        u_p1 = fem.Function(fem.functionspace(domain, ("Lagrange", 1, (domain.geometry.dim,))))
        p_p1 = fem.Function(fem.functionspace(domain, ("Lagrange", 1)))
        u_p1.interpolate(u_sol)
        p_p1.interpolate(p_sol)

        if cache_coords is None:
            cache_coords = p_p1.function_space.tabulate_dof_coordinates()[:, :2].copy()
        
        # components separately so rows follow the P1 ordering
        u_p1_x = u_p1.sub(0).collapse()
        u_p1_y = u_p1.sub(1).collapse()
        velocity_history.append(
            np.column_stack((u_p1_x.x.array.copy(), u_p1_y.x.array.copy()))
        )
        pressure_history.append(p_p1.x.array.copy())

    speeds = np.linalg.norm(u_sol.x.array.reshape(-1, domain.geometry.dim), axis=1)
    if step % 25 == 0:
        print(f"Time t = {t:.3f}s | Max Velocity: {np.max(speeds):.6e} m/s | CV Pressure: {p_cv_outlet.value:.2f} Pa | "
              f"Portal Q={portal_inflow_rt:.3e} Artery Q={artery_inflow_rt:.3e} Outlet Q={outlet_flow_rt:.3e} "
              f"MassErr={mass_err_rt:.3e} DivL2={div_l2_rt:.3e}")

# Save outputs for the exporter
np.savez_compressed(
    config.OUTPUT_DIR / "raw_sim_cache.npz",
    cache_format_version=config.CACHE_FORMAT_VERSION,
    inlet_velocity_convention="axial_x_only",
    grad_div_gamma=config.GRAD_DIV_GAMMA,
    dt=config.DT_VAL,
    time=np.array(time_history),
    velocity=np.array(velocity_history),  # P1 visualization: (T, N_nodes, 2)
    pressure=np.array(pressure_history),  # P1 native pressure: (T, N_nodes)
    coords=np.array(cache_coords),         # P1 pressure DOF coordinates, m
    native_p2_store=native_p2_cache_path.name,
    portal_inflow=np.array(portal_flux_history),
    artery_inflow=np.array(artery_flux_history),
    outlet_flow=np.array(outlet_flux_history),
    runtime_mass_imbalance=np.array(mass_error_history),
    runtime_divergence_l2=np.array(divergence_history),
    runtime_portal_inlet_velocity_rmse=np.array(portal_bc_rmse_history),
    runtime_artery_inlet_velocity_rmse=np.array(artery_bc_rmse_history),
    runtime_wall_velocity_rmse=np.array(wall_bc_rmse_history),
)
if native_p2_file is not None:
    native_p2_file.close()
print("CFD Simulation Complete! Raw solution cached for export.")
