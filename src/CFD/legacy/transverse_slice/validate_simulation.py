from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import config

# physiological ranges
GRADIENT_RANGE_MMHG = (1.0, 6.0)
SINUSOID_SPEED_RANGE_UM_PER_S = (100.0, 600.0)
# u.n on the boundary, relative to the tangential speed
NOFLUX_RELATIVE_TOLERANCE = 0.01
PRESSURE_REFERENCE_TOLERANCE_PA = 1.0

VESSEL_REGIONS = {
    "portal": (config.SLICE_PV_CENTER, config.SLICE_PV_D / 2.0),
    "artery": (config.SLICE_HA_CENTER, config.SLICE_HA_D / 2.0),
    "central": (config.SLICE_CV_CENTER, config.SLICE_CV_D / 2.0),
}
INTERFACE_VESSEL = {
    "portal__sinusoid": "portal",
    "artery__sinusoid": "artery",
    "sinusoid__central": "central",
}


class Report:
    def __init__(self):
        self.entries = []

    def record(self, check, status, message, value=None):
        self.entries.append({"check": check, "status": status,
                             "message": message, "value": value})

    def ok(self, check, message, value=None):
        self.record(check, "PASS", message, value)

    def warn(self, check, message, value=None):
        self.record(check, "WARN", message, value)

    def fail(self, check, message, value=None):
        self.record(check, "FAIL", message, value)

    def require(self, check, condition, message, value=None):
        (self.ok if condition else self.fail)(check, message, value)
        return condition

    @property
    def failed(self):
        return [entry for entry in self.entries if entry["status"] == "FAIL"]

    @property
    def warned(self):
        return [entry for entry in self.entries if entry["status"] == "WARN"]


def check_schema(dataset, raw, report):
    for key in ("K_gt", "source_terms_per_s", "diagnostics", "coordinate_unit",
                "velocity_unit", "pressure_unit", "pressure_reference"):
        report.require("schema", key in raw.files, f"'{key}' present in the npz")
    for group in ("domains", "interfaces", "boundaries"):
        if not report.require("schema", group in dataset, f"'{group}' group present"):
            continue
        for name, block in dataset[group].items():
            label = f"{group}/{name}"
            for field in ("xy", "u_gt", "p_gt"):
                if field not in block:
                    report.fail("schema", f"{label} missing '{field}'")
                    continue
                values = np.asarray(block[field])
                if not np.isfinite(values).all():
                    report.fail("schema", f"{label}.{field} has non-finite values")
            n = len(block["xy"])
            shapes_ok = (np.asarray(block["xy"]).shape == (n, 2)
                         and np.asarray(block["u_gt"]).shape == (n, 2)
                         and np.asarray(block["p_gt"]).shape == (n,))
            report.require("schema", shapes_ok, f"{label} shapes consistent (n={n})")
    if "sparse_observations" in dataset:
        block = dataset["sparse_observations"]
        report.require("schema",
                       len(block["xy"]) == len(block["u_obs"]) == len(block["p_obs"]),
                       f"sparse_observations consistent (n={len(block['xy'])})")


def check_geometry(dataset, report):
    length, height = config.SLICE_DOMAIN_L, config.SLICE_DOMAIN_H
    tol = 1e-6
    for name, block in dataset["domains"].items():
        xy = np.asarray(block["xy"])
        inside = (xy[:, 0] >= -tol) & (xy[:, 0] <= length + tol) \
            & (np.abs(xy[:, 1]) <= height / 2.0 + tol)
        report.require("geometry", inside.all(),
                       f"domains/{name}: all points inside the slice",
                       int((~inside).sum()))
        if name == "sinusoid":
            for vessel, (centre, radius) in VESSEL_REGIONS.items():
                distance = np.hypot(xy[:, 0] - centre[0], xy[:, 1] - centre[1])
                intruding = int((distance < radius - tol).sum())
                report.require("geometry", intruding == 0,
                               f"domains/sinusoid: no points inside the {vessel} lumen",
                               intruding)
        else:
            centre, radius = VESSEL_REGIONS[name]
            distance = np.hypot(xy[:, 0] - centre[0], xy[:, 1] - centre[1])
            outside = int((distance > radius + tol).sum())
            report.require("geometry", outside == 0,
                           f"domains/{name}: all points inside its own lumen", outside)

    for name, block in dataset["interfaces"].items():
        centre, radius = VESSEL_REGIONS[INTERFACE_VESSEL[name]]
        xy = np.asarray(block["xy"])
        offset = np.abs(np.hypot(xy[:, 0] - centre[0], xy[:, 1] - centre[1]) - radius)
        report.require("geometry", offset.max() < 1e-6,
                       f"interfaces/{name}: points lie on the interface circle",
                       float(offset.max()))

    xy = np.asarray(dataset["boundaries"]["slice_boundary"]["xy"])
    on_edge = (np.isclose(xy[:, 0], 0.0) | np.isclose(xy[:, 0], length)
               | np.isclose(np.abs(xy[:, 1]), height / 2.0))
    report.require("geometry", on_edge.all(),
                   "boundaries/slice_boundary: points lie on the perimeter",
                   int((~on_edge).sum()))


def check_reference(dataset, report):
    pressure = np.asarray(dataset["domains"]["central"]["p_gt"])
    mean = float(pressure.mean())
    report.require("reference", abs(mean) < PRESSURE_REFERENCE_TOLERANCE_PA,
                   f"mean central-vein pressure is the zero reference ({mean:+.4f} Pa)",
                   mean)


def check_continuity(raw, report):
    sources = raw["source_terms_per_s"].item()
    diagnostics = raw["diagnostics"].item()
    areas = {key: float(value) for key, value in diagnostics["areas_m2"].items()}
    # tags: 1 portal, 2 artery, 4 central
    net = (sources["portal"] * areas["1"] + sources["artery"] * areas["2"]
           + sources["central"] * areas["4"])
    scale = abs(sources["central"] * areas["4"])
    report.require("continuity", abs(net) <= 1e-12 * max(scale, 1e-30),
                   f"net source is zero ({net:+.3e} m^2/s)", net)
    report.require("continuity", sources["sinusoid"] == 0.0,
                   "sinusoidal bed is divergence-free")

    prescribed = diagnostics["prescribed_flow"]
    recovered = diagnostics["recovered_flow"]
    for name in ("portal", "artery", "central"):
        error = abs(recovered[name] - prescribed[name]) / max(abs(prescribed[name]), 1e-30)
        report.require("continuity", error < 1e-4,
                       f"{name} flow recovered to {error:.2e} relative", error)

    residual = diagnostics["continuity_residual_per_s"]
    speed_scale = diagnostics["rms_speed_sinusoid_um_per_s"] * 1e-6
    gradient_scale = speed_scale / (config.SLICE_DOMAIN_H * 1e-6)
    relative = residual / max(gradient_scale, 1e-30)
    report.require("continuity", relative < 1e-2,
                   f"||div u - s|| is {relative:.2e} of the velocity-gradient scale",
                   relative)


def check_boundary(dataset, report):
    block = dataset["boundaries"]["slice_boundary"]
    xy, u = np.asarray(block["xy"]), np.asarray(block["u_gt"])
    length, height = config.SLICE_DOMAIN_L, config.SLICE_DOMAIN_H
    vertical = np.isclose(xy[:, 0], 0.0) | np.isclose(xy[:, 0], length)
    horizontal = np.isclose(np.abs(xy[:, 1]), height / 2.0)
    normal = np.zeros(len(xy))
    normal[vertical] = np.abs(u[vertical, 0])
    normal[horizontal] = np.maximum(normal[horizontal], np.abs(u[horizontal, 1]))
    tangential = float(np.linalg.norm(u, axis=1).mean())
    relative = float(normal.max()) / max(tangential, 1e-30)
    report.require("boundary", relative < NOFLUX_RELATIVE_TOLERANCE,
                   f"u.n on the closed boundary is {relative:.2e} of the tangential speed",
                   relative)


def check_physiology(raw, report):
    diagnostics = raw["diagnostics"].item()
    gradient = diagnostics["portal_to_central_mmhg"]
    low, high = GRADIENT_RANGE_MMHG
    if low <= gradient <= high:
        report.ok("physiology",
                  f"portal-central gradient {gradient:.3f} mmHg in [{low}, {high}]", gradient)
    else:
        report.warn("physiology",
                    f"portal-central gradient {gradient:.3f} mmHg outside [{low}, {high}] "
                    f"-- intended for a diseased-state sweep?", gradient)

    speed = diagnostics["rms_speed_sinusoid_um_per_s"]
    low, high = SINUSOID_SPEED_RANGE_UM_PER_S
    if low <= speed <= high:
        report.ok("physiology", f"sinusoidal speed {speed:.1f} µm/s in [{low}, {high}]", speed)
    else:
        report.warn("physiology",
                    f"sinusoidal speed {speed:.1f} µm/s outside [{low}, {high}]", speed)

    # no pre-sinusoidal resistance, so the arteriole can't reach its true pressure
    artery = diagnostics["artery_to_central_mmhg"]
    if abs(artery - gradient) < 0.5:
        report.warn("physiology",
                    f"arteriole gradient {artery:.3f} mmHg ~ portal {gradient:.3f} mmHg: "
                    f"pre-sinusoidal arteriolar resistance is not modelled", artery)


def check_inverse(raw, report):
    permeability = float(raw["K_gt"])
    report.require("inverse", permeability > 0.0,
                   f"K_gt present and positive ({permeability:.6e} m^2)", permeability)
    screening_um = float(np.sqrt(permeability)) * 1e6
    if screening_um > config.SLICE_HA_D / 2.0:
        report.warn("inverse",
                    f"Brinkman screening length {screening_um:.3f} µm is comparable to the "
                    f"arteriole radius; the Darcy-limit assumption is weakening", screening_um)
    else:
        report.ok("inverse",
                  f"Brinkman screening length {screening_um:.3f} µm keeps the Darcy limit",
                  screening_um)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path,
                        default=config.OUTPUT_DIR / "hepatic_xpinn_slice_dataset.npz")
    parser.add_argument("--json", type=Path, help="Write the validation report here")
    args = parser.parse_args()

    if not args.dataset.exists():
        print(f"VALIDATION FAILED: no dataset at {args.dataset}", file=sys.stderr)
        return 1

    raw = np.load(args.dataset, allow_pickle=True)
    dataset = raw["data"].item()
    report = Report()

    check_schema(dataset, raw, report)
    check_geometry(dataset, report)
    check_reference(dataset, report)
    check_continuity(raw, report)
    check_boundary(dataset, report)
    check_physiology(raw, report)
    check_inverse(raw, report)

    print(f"Slice dataset validation: {args.dataset.name}")
    current = None
    for entry in report.entries:
        if entry["check"] != current:
            current = entry["check"]
            print(f"\n{current}:")
        print(f"  [{entry['status']}] {entry['message']}")

    print(f"\n{len(report.entries)} checks: "
          f"{len(report.entries) - len(report.failed) - len(report.warned)} passed, "
          f"{len(report.warned)} warned, {len(report.failed)} failed")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(
            {"dataset": str(args.dataset), "entries": report.entries,
             "n_failed": len(report.failed), "n_warned": len(report.warned)}, indent=2) + "\n")
        print(f"Report written to: {args.json}")

    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
