from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_SYNTHETIC = Path(__file__).resolve().parent / "synthetic"
if str(_SYNTHETIC) not in sys.path:
    sys.path.insert(0, str(_SYNTHETIC))
import config  # noqa: E402  (path set above)

DEFAULT = config.PRODUCTION_DATASET
GROUPS = ("domains", "interfaces", "boundaries")
SCALARS = ("K_gt", "mu_pa_s", "rho_kg_per_m3", "grad_div_gamma",
           "brinkman_drag_alpha_pa_s_per_m2")


class Checker:
    def __init__(self):
        self.failures = []
        self.count = 0

    def check(self, ok, message):
        self.count += 1
        if not ok:
            self.failures.append(message)
        print(f"  [{'PASS' if ok else 'FAIL'}] {message}")
        return ok


def main(path=None):
    path = Path(path) if path else DEFAULT
    if not path.exists():
        raise SystemExit(f"No dataset at {path}")
    data = np.load(path, allow_pickle=True)
    blocks = data["data"].item()
    diagnostics = data["diagnostics"].item()
    sources = {int(k): float(v) for k, v in data["source_terms_per_s"].item().items()}
    areas = {int(k): float(v) for k, v in diagnostics["areas_m2"].items()}
    subdomains = data["xpinn_subdomains"].item()
    report = Checker()

    print(f"{path.name}  version {data['provenance'].item().get('dataset_version')}  "
          f"geometry {data['provenance'].item()['geometry_sha256'][:12]}\n")

    print("metadata")
    for key in SCALARS:
        report.check(key in data.files and float(data[key]) > 0,
                     f"{key} present and positive")
    report.check(str(data["coordinate_unit"]) == "um", "coordinates are micrometres")
    report.check(str(data["velocity_unit"]) == "m/s", "velocity is m/s")
    report.check(str(data["continuity_form"]) == "div u = s",
                 "continuity form is div u = s instead of div u = 0")
    report.check(abs(float(data["brinkman_drag_alpha_pa_s_per_m2"])
                     - float(data["mu_pa_s"]) / float(data["K_gt"]))
                 <= 1e-9 * float(data["brinkman_drag_alpha_pa_s_per_m2"]),
                 "alpha equals mu / K")

    print("\narray structure")
    for group in GROUPS:
        for name, block in blocks[group].items():
            n = len(block["xy"])
            shapes_ok = (block["xy"].shape == (n, 2) and block["u_gt"].shape == (n, 2)
                         and block["p_gt"].shape == (n,)
                         and block["source_per_s"].shape == (n,)
                         and block["mesh_tag"].shape == (n,))
            finite = all(np.isfinite(block[k]).all()
                         for k in ("xy", "u_gt", "p_gt", "source_per_s"))
            report.check(shapes_ok and finite,
                         f"{group}/{name}: {n} points, shapes agree, all finite")

    print("\nphysics the XPINN enforces")
    wall = blocks["boundaries"]["wall"]
    peak = max(np.linalg.norm(b["u_gt"], axis=1).max()
               for g in GROUPS for b in blocks[g].values())
    worst_slip = np.linalg.norm(wall["u_gt"], axis=1).max()
    report.check(worst_slip / peak < 1e-9,
                 f"no-slip holds at every wall point: worst {worst_slip * 1e6:.3e} um/s "
                 f"= {worst_slip / peak:.2e} of peak")

    mismatched = 0
    for group in GROUPS:
        for block in blocks[group].values():
            expected = np.array([sources.get(int(t), 0.0) for t in block["mesh_tag"]])
            mismatched += int((expected != block["source_per_s"]).sum())
    report.check(mismatched == 0,
                 f"source_per_s agrees with the mesh tag at every point "
                 f"({mismatched} mismatched)")

    bed_tags = set(subdomains["sinusoid"])
    bed = blocks["domains"]["sinusoid"]
    report.check(set(np.unique(bed["mesh_tag"])) <= bed_tags
                 and np.all(bed["source_per_s"] == 0.0),
                 "the Brinkman bed carries no source")

    net = sum(sources[t] * areas[t] for t in sources)
    scale = max(abs(sources[t] * areas[t]) for t in sources)
    report.check(abs(net) <= 1e-9 * scale,
                 f"source terms balance over the domain ({net:+.2e} m^2/s)")

    for name, tags in subdomains.items():
        found = set()
        for group in GROUPS:
            if name in blocks[group]:
                found |= set(int(t) for t in np.unique(blocks[group][name]["mesh_tag"]))
        if found:
            report.check(found <= set(int(t) for t in tags),
                         f"{name} points carry only its declared mesh tags {tuple(tags)}")

    central = blocks["domains"]["central"]
    report.check(abs(central["p_gt"].mean()) < 1.0,
                 f"pressure gauge: mean central-vein pressure is "
                 f"{central['p_gt'].mean():+.3f} Pa (metadata says 0)")

    print("\nsparse observations")
    obs = blocks["sparse_observations"]
    report.check(len(obs["xy"]) == len(obs["u_obs"]) == len(obs["p_obs"]),
                 f"{len(obs['xy'])} observations, arrays agree")
    if "u_gt" in obs and "u_noise_std" in obs:
        du = (obs["u_obs"] - obs["u_gt"]).ravel()
        dp = obs["p_obs"] - obs["p_gt"]
        for label, residual, recorded in (("velocity", du, float(obs["u_noise_std"])),
                                          ("pressure", dp, float(obs["p_noise_std"]))):
            ratio = residual.std() / recorded
            report.check(0.85 < ratio < 1.15,
                         f"{label} noise matches the recorded sigma "
                         f"(measured/recorded = {ratio:.3f})")
    if "bed_index" in obs:
        report.check(np.allclose(bed["xy"][obs["bed_index"]], obs["xy"]),
                     "bed_index points back at the sinusoid points that were sampled")

    print("\npickle-free access")
    try:
        import json
        flat = np.load(path, allow_pickle=False)
        meta = json.loads(str(flat["metadata_json"]))
        agree = True
        for group in GROUPS:
            for name, block in blocks[group].items():
                for field in ("xy", "u_gt", "p_gt", "source_per_s", "mesh_tag"):
                    agree &= np.array_equal(flat[f"{group}__{name}__{field}"], block[field])
        report.check(agree, "flat arrays load with allow_pickle=False and match "
                            "the nested copy exactly")
        report.check(meta["provenance"]["geometry_sha256"]
                     == data["provenance"].item()["geometry_sha256"],
                     "metadata_json carries the same provenance")
    except Exception as error:
        report.check(False, f"pickle-free load failed: {error!r}")

    print("\nresidual floor")
    floor = data["residual_floor"].item()
    for group in GROUPS:
        for name in blocks[group]:
            key = f"{group}/{name}"
            block = blocks[group][name]
            report.check(key in floor and np.isfinite(
                block["residual_floor_relative_median"]),
                f"{key} ships a residual floor "
                f"({block['residual_floor_relative_median']:.2e}), usable_for_pde_residual="
                f"{bool(block['usable_for_pde_residual'])}")

    print(f"\n{report.count - len(report.failures)} of {report.count} checks passed")
    for message in report.failures:
        print(f"  FAILED: {message}")
    return 1 if report.failures else 0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", nargs="?", default=None,
                        help=f"npz to check (default: {DEFAULT})")
    raise SystemExit(main(parser.parse_args().dataset))
