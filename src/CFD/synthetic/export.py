from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np

import config
import figure_io
import figstyle
import solve_flow as solver
import validate

# facet points work as data but not for strong-form residuals
FACET_GROUPS = ("interfaces", "boundaries")


def evaluate(u_sol, p_sol, points_um):
    domain = u_sol.function_space.mesh
    points, cells = validate.locate(domain, points_um)
    missing = np.flatnonzero(cells < 0)
    if len(missing):
        raise ValueError(
            f"{len(missing)} of {len(points_um)} collocation points lie outside the "
            f"mesh; examples (um): {points_um[missing[:5]].tolist()}. "
            f"Regenerate with collocation_points.py.")
    velocity = u_sol.eval(points, cells).reshape(-1, 2)
    pressure = p_sol.eval(points, cells).reshape(-1)
    if not (np.isfinite(velocity).all() and np.isfinite(pressure).all()):
        raise ValueError("Field evaluation produced non-finite values")
    return velocity, pressure


def source_at(point_tags, result):
    sources = {int(k): v for k, v in result["source_terms_per_s"].items()}
    return np.array([sources.get(int(t), 0.0) for t in point_tags])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=float, required=True,
                        help="Calibrated permeability (m^2)")
    parser.add_argument("--out", type=Path,
                        default=config.PRODUCTION_DATASET)
    parser.add_argument("--figure", type=Path,
                        default=config.FIGURE_DIR / "healthy_overview.png")
    parser.add_argument("--obs-figure", type=Path, default=None,
                        help="Sparse-observation figure (default: alongside --figure)")
    args = parser.parse_args()

    manifest_path = config.COLLOCATION_DIR / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}. "
                                f"Run collocation_points.py first.")
    manifest = json.loads(manifest_path.read_text())
    current = config.provenance()
    recorded = manifest.get("provenance", {})
    for key in ("mesh_sha256", "geometry_sha256"):
        if recorded.get(key) != current[key]:
            raise ValueError(
                f"Collocation points are stale: {key} was {recorded.get(key)!r} when "
                f"they were sampled, now {current[key]!r}. Rerun collocation_points.py.")

    print(f"Solving at K = {args.k:.6e} m^2")
    result, solution = solver.solve(args.k, verbose=False)
    u_sol, p_sol = solution.u, solution.p
    report = validate.Report()
    residuals = validate.strong_form_residual(result, solution, manifest, report)

    dataset = {}
    for group in ("domains", "interfaces", "boundaries"):
        dataset[group] = {}
        for name, info in manifest[group].items():
            points_um = np.load(config.COLLOCATION_DIR / info["file"])
            point_tags = np.load(config.COLLOCATION_DIR / info["tag_file"])
            velocity, pressure = evaluate(u_sol, p_sol, points_um)
            key = f"{group}/{name}"
            dataset[group][name] = {
                "xy": points_um,
                "u_gt": velocity,
                "p_gt": pressure,
                "source_per_s": source_at(point_tags, result),
                "mesh_tag": point_tags,
                "usable_for_pde_residual": group not in FACET_GROUPS,
                "residual_floor_relative_median": residuals[key]["momentum_relative_median"],
            }
            speed = np.linalg.norm(velocity, axis=1)
            print(f"  {group:11s} {name:18s} n={len(points_um):5d}  "
                  f"speed {speed.mean() * 1e6:7.1f} um/s  p {pressure.mean():+8.2f} Pa  "
                  f"floor {residuals[key]['momentum_relative_median']:.2e}")

    generator = np.random.default_rng(config.COLLOCATION_SEED)
    bed = dataset["domains"]["sinusoid"]
    count = int(len(bed["xy"]) * config.SPARSE_OBS_RATIO)
    indices = generator.choice(len(bed["xy"]), size=count, replace=False)
    u_noise = config.OBS_NOISE_STD * float(np.std(bed["u_gt"]))
    p_noise = config.OBS_NOISE_STD * float(np.std(bed["p_gt"]))
    dataset["sparse_observations"] = {
        "xy": bed["xy"][indices],
        "u_obs": bed["u_gt"][indices] + generator.normal(
            0.0, u_noise, size=bed["u_gt"][indices].shape),
        "p_obs": bed["p_gt"][indices] + generator.normal(
            0.0, p_noise, size=bed["p_gt"][indices].shape),
        "u_gt": bed["u_gt"][indices],
        "p_gt": bed["p_gt"][indices],
        "bed_index": indices,
        "u_noise_std": u_noise,
        "p_noise_std": p_noise,
        "noise_model": "additive Gaussian, sigma = OBS_NOISE_STD * std(field over the bed)",
    }
    print(f"  sparse observations in the bed: {count}")

    flat = {}
    for group in ("domains", "interfaces", "boundaries"):
        for name, block in dataset[group].items():
            for field, value in block.items():
                flat[f"{group}__{name}__{field}"] = np.asarray(value)
    for field, value in dataset["sparse_observations"].items():
        flat[f"sparse_observations__{field}"] = np.asarray(value)
    metadata = {
        "source_terms_per_s": result["source_terms_per_s"],
        "xpinn_subdomains": {k: list(v) for k, v in config.XPINN_SUBDOMAINS.items()},
        "diagnostics": result,
        "residual_floor": residuals,
        "provenance": config.provenance(),
        "mesh_lc_um": {"coarse": config.MESH_LC_COARSE, "fine": config.MESH_LC_FINE,
                       "sinusoid_wall": config.MESH_LC_SINUSOID_WALL,
                       "source_edge": config.MESH_LC_SOURCE_EDGE},
        "blocks": {g: sorted(dataset[g]) for g in ("domains", "interfaces", "boundaries")},
        "permeability_context": config.permeability_context(args.k),
        "clinical_state": config.clinical_state(result["portal_to_central_mmhg"]),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        **flat,
        metadata_json=json.dumps(metadata, indent=1, default=float),
        data=dataset,
        K_gt=args.k,
        source_terms_per_s=result["source_terms_per_s"],
        xpinn_subdomains=config.XPINN_SUBDOMAINS,
        diagnostics=result,
        residual_floor=residuals,

        # fluid properties, stabilization and mesh sizes, to reproduce the run
        mu_pa_s=config.MU_VAL,
        rho_kg_per_m3=config.RHO_VAL,
        grad_div_gamma=config.GRAD_DIV_GAMMA,
        brinkman_drag_alpha_pa_s_per_m2=config.MU_VAL / args.k,
        brinkman_region_tag=config.TAG_CELL_SINUSOID,
        # context only, since permeability alone can't give a fibrosis stage
        permeability_context=json.dumps(config.permeability_context(args.k)),

        # clinical state comes from the gradient
        clinical_state=config.clinical_state(result["portal_to_central_mmhg"]),
        mesh_lc_um={"coarse": config.MESH_LC_COARSE, "fine": config.MESH_LC_FINE,
                    "sinusoid_wall": config.MESH_LC_SINUSOID_WALL,
                    "source_edge": config.MESH_LC_SOURCE_EDGE},
        momentum_form="rho (u.grad)u - mu lap u + grad p + alpha u = 0, alpha = mu/K in the bed",
        geometry="top_down_lobule",
        provenance=config.provenance(),
        steady=True,
        continuity_form="div u = s",
        coordinate_unit="um",
        velocity_unit="m/s",
        pressure_unit="Pa",
        pressure_reference="mean central-vein lumen pressure = 0",
    )

    print(f"\nDataset written to: {args.out}")
    write_figure(dataset, result, args.figure)
    obs_figure = args.obs_figure or args.figure.with_name(
        args.figure.stem.replace("_overview", "") + "_observations.png")
    write_observations(dataset, result, obs_figure)


def write_observations(dataset, result, path, width="text"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figure_io

    obs = dataset["sparse_observations"]
    bed = dataset["domains"]["sinusoid"]
    u_sigma, p_sigma = float(obs["u_noise_std"]), float(obs["p_noise_std"])

    figstyle.use_style()
    w = {"column": figstyle.COLUMN_WIDTH_IN, "text": figstyle.TEXT_WIDTH_IN}[width]
    figure = plt.figure(figsize=(w, w * 1.00), layout="constrained")
    grid = figure.add_gridspec(2, 3, height_ratios=[1.15, 1.0])

    axis = figure.add_subplot(grid[0, :])
    axis.scatter(bed["xy"][:, 0], bed["xy"][:, 1], s=1.2, c="#DDE1E7",
                 rasterized=True, label=f"sinusoid collocation points ({len(bed['xy'])})")
    scatter = axis.scatter(obs["xy"][:, 0], obs["xy"][:, 1], c=obs["p_obs"], s=30,
                           cmap="coolwarm", edgecolors="white", linewidths=0.4,
                           zorder=3, label=f"observations ({len(obs['xy'])})")
    figure.colorbar(scatter, ax=axis, label="observed pressure (Pa)", fraction=0.022,
                    pad=0.01)
    axis.set_aspect("equal")
    axis.set_xlabel("x (µm)")
    axis.set_ylabel("y (µm)")
    axis.set_title(f"{len(obs['xy'])} sparse observations "
                   f"({config.SPARSE_OBS_RATIO:.0%} of the bed), drawn without replacement "
                   f"with seed {config.COLLOCATION_SEED}", pad=8)
    # below the panel, since the bed fills the axes edge to edge
    axis.legend(markerscale=1.0, loc="upper center", frameon=False, ncol=2,
                bbox_to_anchor=(0.5, -0.46))

    def residual_panel(ax, truth, noisy, sigma, unit, label, colours, names):
        ax.axhline(0.0, color="#8A94A6", lw=1.0, ls="--", zorder=1)
        for offset, style in ((sigma, "-"), (-sigma, "-")):
            ax.axhline(offset, color="#B9C0CB", lw=0.9, ls=style, zorder=1)
        columns = range(truth.shape[1]) if truth.ndim == 2 else (None,)
        for column, colour, name in zip(columns, colours, names):
            t = truth if column is None else truth[:, column]
            n = noisy if column is None else noisy[:, column]
            ax.scatter(t, n - t, s=9, c=colour, alpha=0.75, linewidths=0,
                       zorder=2, label=name)
        # clear band so the sigma label doesn't sit on a point
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.15 * (hi - lo), hi)
        ax.text(0.98, 0.03, f"$\\pm\\sigma$ = {sigma:.3g} {unit}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=figstyle.MICRO_PT, color=figstyle.MUTED)
        ax.set_xlabel(f"ground truth ({unit})")
        ax.set_ylabel(f"observed - truth ({unit})")
        ax.set_title("\n".join(textwrap.wrap(label, 30)))
        ax.legend(frameon=False, loc="upper left", ncol=1)

    speed = np.linalg.norm(obs["u_gt"], axis=1).mean() * 1e6
    residual_panel(figure.add_subplot(grid[1, 0]), obs["u_gt"] * 1e6,
                   obs["u_obs"] * 1e6, u_sigma * 1e6, "µm/s",
                   f"velocity, noise is {u_sigma * 1e6 / speed:.1%} of the mean bed speed",
                   ("#2C6FBB", "#C0392B"), ("$u_x$", "$u_y$"))
    p_range = obs["p_gt"].max() - obs["p_gt"].min()
    residual_panel(figure.add_subplot(grid[1, 1]), obs["p_gt"], obs["p_obs"], p_sigma,
                   "Pa", f"pressure, noise is {p_sigma / p_range:.1%} of the bed drop",
                   ("#7D3C98",), ("pressure",))

    ax = figure.add_subplot(grid[1, 2])
    bins = np.linspace(-4, 4, 33)
    for residual, sigma, colour, name in (
            ((obs["u_obs"] - obs["u_gt"]).ravel(), u_sigma, "#2C6FBB", "velocity"),
            (obs["p_obs"] - obs["p_gt"], p_sigma, "#7D3C98", "pressure")):
        ax.hist(residual / sigma, bins=bins, density=True, histtype="step", lw=1.6,
                color=colour, label=f"{name}  (measured/recorded = "
                                    f"{residual.std() / sigma:.3f})")
    centres = np.linspace(-4, 4, 200)
    ax.plot(centres, np.exp(-0.5 * centres ** 2) / np.sqrt(2 * np.pi), color="#8A94A6",
            lw=1.2, ls="--", label="$\\mathcal{N}(0,1)$")
    ax.set_xlabel("(observed - truth) / recorded $\\sigma$")
    ax.set_ylabel("density")
    ax.set_title("noise against the recorded $\\sigma$")
    # the labels are wider than the panel, so the legend goes underneath it
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.30),
              fontsize=figstyle.MICRO_PT)

    figure.suptitle(
        f"Sparse observations, the inverse problem's only input   "
        f"($K$ = {result['permeability_m2']:.4e} m$^2$, "
        f"{result['portal_to_central_mmhg']:.2f} mmHg)", y=0.97)
    for written in figure_io.save(figure, path, dpi=150):
        print(f"Observation figure written to: {written}")


def write_figure(dataset, result, path, width="column"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    all_xy = np.vstack([b["xy"] for g in ("domains",) for b in dataset[g].values()])
    all_u = np.vstack([b["u_gt"] for g in ("domains",) for b in dataset[g].values()])
    all_p = np.concatenate([b["p_gt"] for g in ("domains",) for b in dataset[g].values()])
    speed = np.linalg.norm(all_u, axis=1) * 1e6

    figstyle.use_style()

    aspect = {"column": 1.10, "text": 0.77}[width]
    figure, axes = figstyle.figure(width, aspect, nrows=3, sharex=True)
    for axis, values, label, cmap in (
            (axes[0], speed, "speed (µm/s)", "viridis"),
            (axes[1], all_p, "pressure (Pa)", "coolwarm")):
        scatter = axis.scatter(all_xy[:, 0], all_xy[:, 1], c=values, s=2.5, cmap=cmap,
                               rasterized=True)
        figure.colorbar(scatter, ax=axis, label=label, fraction=0.025)
        axis.set_aspect("equal")
        axis.set_ylabel("y (µm)")

    step = max(1, len(all_xy) // 900)
    axes[2].quiver(all_xy[::step, 0], all_xy[::step, 1],
                   all_u[::step, 0], all_u[::step, 1],
                   speed[::step], cmap="viridis", scale=8e-3, width=0.0018,
                   rasterized=True)
    axes[2].set_aspect("equal")
    axes[2].set_xlabel("x (µm)")
    axes[2].set_ylabel("y (µm)")
    axes[2].set_title("velocity direction")

    facts = [f"K = {result['permeability_m2']:.4e} m$^2$",
             f"portal-central {result['portal_to_central_mmhg']:.3f} mmHg",
             f"sinusoid {result['mean_speed_sinusoid_um_per_s']:.0f} µm/s"]
    sep = "\n" if width == "column" else "   "
    axes[0].set_title("XPINN dataset" + (":\n" if width == "column" else ": ")
                      + sep.join(facts), pad=8)
    for written in figure_io.save(figure, path, dpi=150):
        print(f"Overview figure written to: {written}")


if __name__ == "__main__":
    main()
