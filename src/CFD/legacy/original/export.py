from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import h5py
from scipy.spatial import cKDTree
from mpi4py import MPI
from dolfinx import fem, geometry
from dolfinx.io import gmsh as gmshio

import config


print("Step 3: Exporting Unified XPINN Dataset")

COLLOCATION_DIR = config.COLLOCATION_DIR
MANIFEST_PATH = COLLOCATION_DIR / "manifest.json"
RAW_CACHE_PATH = config.OUTPUT_DIR / "raw_sim_cache.npz"
OUTPUT_PATH = config.OUTPUT_DIR / "hepatic_xpinn_dataset.npz"
SOURCE_TO_OUTPUT_CATEGORY = {"collocation": "domains", "domains": "domains",
                             "interfaces": "interfaces", "boundaries": "boundaries"}


def read_manifest():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest at {MANIFEST_PATH}. Run the collocation generator first.")
    with MANIFEST_PATH.open() as handle:
        manifest = json.load(handle)
    unknown = set(manifest) - set(SOURCE_TO_OUTPUT_CATEGORY)
    if unknown:
        raise ValueError(f"Unsupported manifest categories: {sorted(unknown)}")
    if "collocation" in manifest and "domains" in manifest:
        raise ValueError("Manifest contains both 'collocation' and 'domains'; use only one interior-point category.")
    required = {"collocation", "interfaces", "boundaries"}
    missing = required - set(manifest)
    if missing:
        raise ValueError(f"Manifest is missing required categories: {sorted(missing)}")
    return manifest


def load_cache():
    if not RAW_CACHE_PATH.exists():
        raise FileNotFoundError(f"Missing simulation cache at {RAW_CACHE_PATH}. Run solve_flow.py first.")
    cache = np.load(RAW_CACHE_PATH)
    required = {"time", "pressure", "coords", "native_p2_store"}
    missing = required - set(cache.files)
    if missing:
        raise ValueError(f"Simulation cache is missing arrays: {sorted(missing)}")
    times = np.asarray(cache["time"], dtype=float)
    pressure = np.asarray(cache["pressure"], dtype=float)
    pressure_coords = np.asarray(cache["coords"], dtype=float)
    native_p2_path = RAW_CACHE_PATH.parent / str(np.asarray(cache["native_p2_store"]).item())
    if not native_p2_path.exists():
        raise FileNotFoundError(f"Missing native P2 store: {native_p2_path}. Rerun solve_flow.py.")
    native_p2_file = h5py.File(native_p2_path, "r")
    for name in ("time", "velocity", "dof_coords"):
        if name not in native_p2_file:
            native_p2_file.close()
            raise ValueError(f"Native P2 store is missing dataset '{name}'. Rerun solve_flow.py.")
    velocity_p2 = native_p2_file["velocity"]
    velocity_p2_times = np.asarray(native_p2_file["time"], dtype=float)
    velocity_p2_coords = np.asarray(native_p2_file["dof_coords"], dtype=float)
    if times.ndim != 1 or len(times) < 2 or not np.all(np.diff(times) > 0):
        raise ValueError("Cached time values must be strictly increasing and contain at least two samples.")
    if velocity_p2.ndim != 2 or velocity_p2.shape[0] != len(times):
        native_p2_file.close()
        raise ValueError("Expected native P2 velocity coefficients with shape (T, N_velocity_dofs).")
    if not np.allclose(velocity_p2_times, times):
        native_p2_file.close()
        raise ValueError("Native P2 and raw-cache time arrays differ. Rerun solve_flow.py.")
    if pressure.ndim != 2 or pressure.shape[0] != len(times):
        native_p2_file.close()
        raise ValueError("Expected P1 pressure coefficients with shape (T, N_pressure_dofs).")
    if pressure_coords.shape != (pressure.shape[1], 2):
        native_p2_file.close()
        raise ValueError("P1 pressure coordinate metadata does not match the cached pressure coefficients.")
    if velocity_p2_coords.ndim != 2 or velocity_p2_coords.shape[1] != 2:
        native_p2_file.close()
        raise ValueError("P2 velocity coordinate metadata must have shape (N_block_dofs, 2).")
    if velocity_p2.shape[1] != 2 * len(velocity_p2_coords):
        native_p2_file.close()
        raise ValueError("P2 coefficient count must equal twice its block-DOF coordinate count.")
    if not all(np.isfinite(values).all() for values in (times, pressure, pressure_coords, velocity_p2_coords)):
        native_p2_file.close()
        raise ValueError("The CFD cache contains NaN or infinite values.")
    return times, velocity_p2, pressure, pressure_coords, velocity_p2_coords, native_p2_file


def locate_cells(domain, points_m):
    points_3d = np.zeros((len(points_m), 3), dtype=np.float64)
    points_3d[:, :2] = points_m
    tree = geometry.bb_tree(domain, domain.topology.dim)
    candidates = geometry.compute_collisions_points(tree, points_3d)
    collisions = geometry.compute_colliding_cells(domain, candidates, points_3d)
    cells = np.full(len(points_m), -1, dtype=np.int32)
    for index in range(len(points_m)):
        links = collisions.links(index)
        if len(links):
            cells[index] = links[0]
    invalid = np.flatnonzero(cells < 0)
    if len(invalid):
        examples = points_m[invalid[:5]] * 1e6
        raise ValueError(
            f"{len(invalid)} of {len(points_m)} points lie outside the CFD mesh; "
            f"examples in micrometres: {examples.tolist()}. Regenerate collocation points from the CFD geometry."
        )
    return points_3d, cells


def coordinate_remap(cached_coords, current_coords, label):
    if cached_coords.shape != current_coords.shape:
        raise ValueError(f"Cached {label} coordinates do not match the current mesh shape.")
    tree = cKDTree(cached_coords)
    distances, indices = tree.query(current_coords)
    tolerance = 1e-10
    if np.max(distances, initial=0.0) > tolerance:
        raise ValueError(
            f"Cached {label} coordinates do not match the current mesh; "
            f"maximum coordinate distance is {np.max(distances):.3e} m. Rerun solve_flow.py."
        )
    if len(np.unique(indices)) != len(indices):
        raise ValueError(f"Cached {label} coordinate mapping is not one-to-one.")
    return indices


class FieldInterpolator:
    def __init__(self, domain, times, velocity_p2, pressure, velocity_remap=None):
        self.times, self.velocity_p2, self.pressure = times, velocity_p2, pressure
        self.velocity_remap = velocity_remap
        self.velocity_function = fem.Function(fem.functionspace(domain, ("Lagrange", 2, (domain.geometry.dim,))))
        self.pressure_function = fem.Function(fem.functionspace(domain, ("Lagrange", 1)))

    def _evaluate_at_indices(self, points, cells, time_indices):
        velocity_result = np.empty((len(points), 2), dtype=float)
        pressure_result = np.empty(len(points), dtype=float)
        for time_index in np.unique(time_indices):
            selection = np.flatnonzero(time_indices == time_index)
            velocity_coefficients = np.asarray(self.velocity_p2[time_index])
            if self.velocity_remap is not None:
                velocity_coefficients = velocity_coefficients[self.velocity_remap]
            self.velocity_function.x.array[:] = velocity_coefficients
            self.pressure_function.x.array[:] = self.pressure[time_index]
            self.velocity_function.x.scatter_forward()
            self.pressure_function.x.scatter_forward()
            velocity_result[selection] = self.velocity_function.eval(points[selection], cells[selection])
            pressure_result[selection] = self.pressure_function.eval(points[selection], cells[selection]).reshape(-1)
        return velocity_result, pressure_result

    def evaluate(self, points_m, query_times):
        tolerance = 100.0 * np.finfo(float).eps * max(1.0, abs(self.times[0]), abs(self.times[-1]))
        if query_times.min() < self.times[0] - tolerance or query_times.max() > self.times[-1] + tolerance:
            raise ValueError(
                f"Collocation times [{query_times.min():.6g}, {query_times.max():.6g}] s fall outside the saved CFD "
                f"interval [{self.times[0]:.6g}, {self.times[-1]:.6g}] s. Refusing temporal extrapolation."
            )
        query_times = np.clip(query_times, self.times[0], self.times[-1])
        points, cells = locate_cells(self.velocity_function.function_space.mesh, points_m)
        upper = np.searchsorted(self.times, query_times, side="left")
        upper = np.clip(upper, 0, len(self.times) - 1)
        lower = np.maximum(upper - 1, 0)
        exact = np.isclose(self.times[upper], query_times)
        lower[exact] = upper[exact]
        lower_velocity, lower_pressure = self._evaluate_at_indices(points, cells, lower)
        if np.array_equal(lower, upper):
            return lower_velocity, lower_pressure
        upper_velocity, upper_pressure = self._evaluate_at_indices(points, cells, upper)
        denominator = self.times[upper] - self.times[lower]
        weight = np.zeros(len(query_times))
        nonzero = denominator > 0.0
        weight[nonzero] = (query_times[nonzero] - self.times[lower[nonzero]]) / denominator[nonzero]
        return ((1.0 - weight[:, None]) * lower_velocity + weight[:, None] * upper_velocity,
                (1.0 - weight) * lower_pressure + weight * upper_pressure)


def load_points(info):
    path = COLLOCATION_DIR / info["file"]
    if not path.exists():
        raise FileNotFoundError(f"Manifest references missing point file: {path}")
    points = np.asarray(np.load(path), dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0 or not np.isfinite(points).all():
        raise ValueError(f"Expected a finite, non-empty (N, 3) x-y-t array in {path}")
    if "n_points" in info and info["n_points"] != len(points):
        raise ValueError(f"Point count mismatch for {path}: manifest={info['n_points']}, file={len(points)}")
    return points


def main():
    manifest = read_manifest()
    sim_times, sim_velocity_p2, sim_pressure, pressure_coords, velocity_p2_coords, native_p2_file = load_cache()
    mesh_data = gmshio.read_from_msh(str(config.MSH_PATH), MPI.COMM_WORLD, rank=0, gdim=2)
    domain = mesh_data.mesh
    if domain.comm.size != 1:
        raise RuntimeError("The current cache stores rank-local data; export with one MPI rank only.")
    # mesh is in micrometers, physics in SI
    domain.geometry.x[:] *= 1e-6
    try:
        p1_space = fem.functionspace(domain, ("Lagrange", 1))
        p2_velocity_space = fem.functionspace(domain, ("Lagrange", 2, (domain.geometry.dim,)))
        if sim_pressure.shape[1] != p1_space.dofmap.index_map.size_local:
            raise ValueError("Cached P1 pressure DOF count does not match the current mesh.")
        if sim_velocity_p2.shape[1] != len(fem.Function(p2_velocity_space).x.array):
            raise ValueError("Cached native P2 velocity DOF count does not match the current mesh.")
        pressure_remap = coordinate_remap(
            pressure_coords, p1_space.tabulate_dof_coordinates()[:, :2], "P1 pressure"
        )
        velocity_block_remap = coordinate_remap(
            velocity_p2_coords, p2_velocity_space.tabulate_dof_coordinates()[:, :2], "P2 velocity"
        )
        # vector coefficients are interleaved (u_x0, u_y0, u_x1, ...)
        velocity_remap = np.column_stack((2 * velocity_block_remap,
                                          2 * velocity_block_remap + 1)).ravel()
        sim_pressure = sim_pressure[:, pressure_remap]
        interpolator = FieldInterpolator(
            domain, sim_times, sim_velocity_p2, sim_pressure, velocity_remap
        )

        dataset_out = {}
        for source_category, entries in manifest.items():
            category = SOURCE_TO_OUTPUT_CATEGORY[source_category]
            dataset_out[category] = {}
            for name, info in entries.items():
                points_xyt_um = load_points(info)
                velocity_gt, pressure_gt = interpolator.evaluate(points_xyt_um[:, :2] * 1e-6, points_xyt_um[:, 2])
                dataset_out[category][name] = {"xyt": points_xyt_um, "u_gt": velocity_gt, "p_gt": pressure_gt}
                print(f"Mapped GT for [{category.upper()}] {name}: {len(points_xyt_um)} points")

        sinusoid_data = dataset_out["domains"]["sinusoid"]
        number_observations = int(len(sinusoid_data["xyt"]) * config.SPARSE_OBS_RATIO)
        generator = np.random.default_rng(42)
        observation_indices = generator.choice(len(sinusoid_data["xyt"]), size=number_observations, replace=False)
        velocity_noise = generator.normal(0.0, config.OBS_NOISE_STD * np.std(sinusoid_data["u_gt"]),
                                          size=sinusoid_data["u_gt"][observation_indices].shape)
        pressure_noise = generator.normal(0.0, config.OBS_NOISE_STD * np.std(sinusoid_data["p_gt"]),
                                          size=sinusoid_data["p_gt"][observation_indices].shape)
        dataset_out["sparse_observations"] = {
            "xyt": sinusoid_data["xyt"][observation_indices],
            "u_obs": sinusoid_data["u_gt"][observation_indices] + velocity_noise,
            "p_obs": sinusoid_data["p_gt"][observation_indices] + pressure_noise,
        }
        np.savez_compressed(OUTPUT_PATH, data=dataset_out, K_gt=config.K_VAL,
                            coordinate_unit="um", velocity_unit="m/s", pressure_unit="Pa")
        print(f"\nExport complete: {OUTPUT_PATH}")
    finally:
        native_p2_file.close()


if __name__ == "__main__":
    main()
