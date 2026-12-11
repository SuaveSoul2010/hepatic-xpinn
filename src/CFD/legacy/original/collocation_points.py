import numpy as np
from scipy.stats.qmc import LatinHypercube
import json
import os


CONFIG = {
    "seed": 0,

    # length of the cardiac cycle in seconds
    "T_MAX": 1.0,

    # each region is an idealized rectangle, in cm
    "domains": {
        "artery":   {"x": (0.0, 2.0), "y": (0.5, 1.0)},
        "portal":   {"x": (0.0, 2.0), "y": (0.0, 0.5)},
        "sinusoid": {"x": (2.0, 5.0), "y": (0.0, 1.0)},
        "central":  {"x": (5.0, 6.0), "y": (0.0, 1.0)},
    },

    "n_collocation": {
        "artery": 2000,
        "portal": 2000,
        "sinusoid": 4000,   # the hardest region, so it gets the most points
        "central": 2000,
    },

    # "x" is a vertical line, "y" a horizontal one
    "interfaces": [
        {"pair": ("artery", "sinusoid"),   "axis": "x", "fixed": 2.0, "range": (0.5, 1.0), "n_points": 500},
        {"pair": ("portal", "sinusoid"),   "axis": "x", "fixed": 2.0, "range": (0.0, 0.5), "n_points": 500},
        {"pair": ("sinusoid", "central"),  "axis": "x", "fixed": 5.0, "range": (0.0, 1.0), "n_points": 500},
    ],

    # inlets and outlet
    "boundaries": {
        "artery_inlet":   {"domain": "artery",   "axis": "x", "fixed": 0.0, "range": (0.5, 1.0), "n_points": 300},
        "portal_inlet":   {"domain": "portal",   "axis": "x", "fixed": 0.0, "range": (0.0, 0.5), "n_points": 300},
        "central_outlet": {"domain": "central",  "axis": "x", "fixed": 6.0, "range": (0.0, 1.0), "n_points": 300},
    },

    # "lhs" (Latin hypercube), "uniform" or "grid"
    "sampling_method": "lhs",

    "output_dir": "../collocation_data",
}

def sample_interior(bounds_x, bounds_y, t_max, n_points, method="lhs", seed=0):
    # (x, y, t) points inside a rectangle
    if method == "lhs":
        sampler = LatinHypercube(d=3, seed=seed)
        raw = sampler.random(n_points)
    elif method == "uniform":
        rng = np.random.default_rng(seed)
        raw = rng.uniform(0, 1, size=(n_points, 3))
    elif method == "grid":
        n_per_dim = max(2, round(n_points ** (1 / 3)))
        lin = np.linspace(0, 1, n_per_dim)
        gx, gy, gt = np.meshgrid(lin, lin, lin)
        raw = np.stack([gx.ravel(), gy.ravel(), gt.ravel()], axis=1)
    else:
        raise ValueError(f"Unknown sampling method: {method}")

    x = bounds_x[0] + raw[:, 0] * (bounds_x[1] - bounds_x[0])
    y = bounds_y[0] + raw[:, 1] * (bounds_y[1] - bounds_y[0])
    t = raw[:, 2] * t_max
    return np.stack([x, y, t], axis=1)


def sample_line(fixed_val, axis, value_range, t_max, n_points, method="lhs", seed=0):
    if method == "lhs":
        sampler = LatinHypercube(d=2, seed=seed)
        raw = sampler.random(n_points)
    else:
        rng = np.random.default_rng(seed)
        raw = rng.uniform(0, 1, size=(n_points, 2))

    varying = value_range[0] + raw[:, 0] * (value_range[1] - value_range[0])
    t = raw[:, 1] * t_max

    if axis == "x":
        x = np.full(n_points, fixed_val)
        y = varying
    elif axis == "y":
        x = varying
        y = np.full(n_points, fixed_val)
    else:
        raise ValueError(f"axis must be 'x' or 'y', got {axis}")

    return np.stack([x, y, t], axis=1)


def generate_all(config=CONFIG):
    seed = config["seed"]
    t_max = config["T_MAX"]
    method = config["sampling_method"]

    results = {"collocation": {}, "interfaces": {}, "boundaries": {}}

    # Collocation points
    for i, (name, bounds) in enumerate(config["domains"].items()):
        n_pts = config["n_collocation"][name]
        pts = sample_interior(
            bounds["x"], bounds["y"], t_max, n_pts,
            method=method, seed=seed + i
        )
        results["collocation"][name] = pts

    # Interface points
    for j, entry in enumerate(config["interfaces"]):
        name = f"{entry['pair'][0]}__{entry['pair'][1]}"
        pts = sample_line(
            entry["fixed"], entry["axis"], entry["range"], t_max,
            entry["n_points"], method=method, seed=seed + 100 + j
        )
        results["interfaces"][name] = pts

    # Boundary points
    for k, (name, entry) in enumerate(config["boundaries"].items()):
        pts = sample_line(
            entry["fixed"], entry["axis"], entry["range"], t_max,
            entry["n_points"], method=method, seed=seed + 200 + k
        )
        results["boundaries"][name] = pts

    return results


def save_results(results, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    manifest = {"collocation": {}, "interfaces": {}, "boundaries": {}}

    for category, entries in results.items():
        for name, pts in entries.items():
            fname = f"{category}_{name}.npy"
            path = os.path.join(output_dir, fname)
            np.save(path, pts)
            manifest[category][name] = {"file": fname, "n_points": pts.shape[0]}

    with open(os.path.join(output_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def print_summary(results):
    print("Collocation point generation summary")
    print("=" * 45)
    total = 0
    for category, entries in results.items():
        print(f"\n{category.upper()}:")
        for name, pts in entries.items():
            print(f"  {name:30s} {pts.shape[0]:6d} points   "
                  f"x:[{pts[:,0].min():.2f},{pts[:,0].max():.2f}]  "
                  f"y:[{pts[:,1].min():.2f},{pts[:,1].max():.2f}]  "
                  f"t:[{pts[:,2].min():.3f},{pts[:,2].max():.3f}]")
            total += pts.shape[0]
    print(f"\nTotal points generated: {total}")


def plot_layout(results, config, save_path=None, t_slice=None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {"artery": "crimson", "portal": "steelblue",
              "sinusoid": "darkorange", "central": "seagreen"}

    def maybe_filter(pts):
        if t_slice is None:
            return pts
        window = config["T_MAX"] * 0.02
        mask = np.abs(pts[:, 2] - t_slice) < window
        return pts[mask]

    for name, pts in results["collocation"].items():
        p = maybe_filter(pts)
        ax.scatter(p[:, 0], p[:, 1], s=4, alpha=0.5,
                   color=colors.get(name, "gray"), label=f"{name} (collocation)")

    for name, pts in results["interfaces"].items():
        p = maybe_filter(pts)
        ax.scatter(p[:, 0], p[:, 1], s=10, color="black", marker="x")

    for name, pts in results["boundaries"].items():
        p = maybe_filter(pts)
        ax.scatter(p[:, 0], p[:, 1], s=14, color="purple", marker="^")

    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_title("Collocation / interface / boundary point layout"
                 + (f"  (t \u2248 {t_slice:.2f}s)" if t_slice is not None else ""))
    ax.legend(loc="upper right", fontsize=8, markerscale=2)
    ax.set_aspect("equal")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Layout figure saved to: {save_path}")
    return fig


if __name__ == "__main__":
    results = generate_all(CONFIG)
    print_summary(results)
    manifest = save_results(results, CONFIG["output_dir"])
    print(f"\nSaved to: {CONFIG['output_dir']}")
    fig_path = os.path.join(CONFIG["output_dir"], "layout_snapshot.png")
    plot_layout(results, CONFIG, save_path=fig_path, t_slice=0.5)
