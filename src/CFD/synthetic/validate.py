from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import ufl
from dolfinx import fem, geometry

import config
import solve_flow as solver

MASS_TOLERANCE = 1e-4          # relative, per region
INTERFACE_TOLERANCE = 1e-9     # relative jump across an interface
WALL_SLIP_TOLERANCE = 1e-9     # relative to the peak speed
# looser pointwise, since wall points sit on facets and read round-off
WALL_POINT_SLIP_TOLERANCE = 1e-6
# traction continuity only holds weakly
TRACTION_TOLERANCE = 2e-2
RESIDUAL_SPACE_DEGREE = 2      # common sampling space, see strong_form_residual


class Report:
    def __init__(self):
        self.entries = []

    def add(self, check, status, message, value=None):
        self.entries.append({"check": check, "status": status,
                             "message": message, "value": value})

    def require(self, check, ok, message, value=None):
        self.add(check, "PASS" if ok else "FAIL", message, value)
        return ok

    def warn(self, check, message, value=None):
        self.add(check, "WARN", message, value)

    @property
    def failed(self):
        return [e for e in self.entries if e["status"] == "FAIL"]

    @property
    def warned(self):
        return [e for e in self.entries if e["status"] == "WARN"]


def _min_barycentric(corners, points):
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    cross = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    area = cross(b - a, c - a)
    l0 = cross(b - points, c - points) / area
    l1 = cross(c - points, a - points) / area
    return np.minimum(np.minimum(l0, l1), 1.0 - l0 - l1)


def locate(domain, points_um):
    pts = np.zeros((len(points_um), 3))
    pts[:, :2] = points_um * 1e-6
    tree = geometry.bb_tree(domain, domain.topology.dim)
    candidates = geometry.compute_collisions_points(tree, pts)
    collisions = geometry.compute_colliding_cells(domain, candidates, pts)
    cells = np.full(len(pts), -1, dtype=np.int32)
    links = np.asarray(collisions.array, dtype=np.int32)
    if not len(links):
        return pts, cells
    offsets = np.asarray(collisions.offsets)
    owner = np.repeat(np.arange(len(pts)), np.diff(offsets))
    corners = domain.geometry.x[:, :2][np.asarray(domain.geometry.dofmaps[0])[links]]
    depth = _min_barycentric(corners, pts[owner, :2])
    # sort by point then depth, so the last entry is the deepest
    order = np.lexsort((depth, owner))
    deepest = order[np.flatnonzero(np.diff(owner[order], append=-1) != 0)]
    cells[owner[deepest]] = links[deepest]
    return pts, cells


def gate3(result, solution, report):
    u_sol, p_sol = solution.u, solution.p
    domain, cell_tags, facet_tags = solution.domain, solution.cell_tags, solution.facet_tags
    dx = ufl.Measure("dx", domain=domain, subdomain_data=cell_tags)
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    dS = ufl.Measure("dS", domain=domain, subdomain_data=facet_tags)
    normal = ufl.FacetNormal(domain)

    # conservation
    areas = {int(k): v for k, v in result["areas_m2"].items()}
    sources = {int(k): v for k, v in result["source_terms_per_s"].items()}
    net = sum(sources[t] * areas[t] for t in sources)
    scale = max(abs(sources[t] * areas[t]) for t in sources)
    report.require("conservation", abs(net) <= 1e-12 * scale,
                   f"net source is zero ({net:+.3e} m^2/s)", net)
    for name in ("portal", "artery", "central"):
        prescribed = result["prescribed_flow"][name]
        recovered = result["recovered_flow"][name]
        error = abs(recovered - prescribed) / max(abs(prescribed), 1e-30)
        report.require("conservation", error < MASS_TOLERANCE,
                       f"{name} flow recovered to {error:.2e} relative "
                       f"(tolerance {MASS_TOLERANCE:.0e})", error)

    # boundary conditions
    peak = result["peak_speed_um_per_s"] * 1e-6
    wall_length = solver.assemble_scalar(1.0 * ds(config.TAG_FACET_WALL))
    slip = math.sqrt(solver.assemble_scalar(
        ufl.dot(u_sol, u_sol) * ds(config.TAG_FACET_WALL)) / wall_length)
    report.require("boundary", slip / peak < WALL_SLIP_TOLERANCE,
                   f"no-slip holds on the wall: RMS speed {slip / peak:.2e} of peak",
                   slip / peak)
    wall_flux = solver.assemble_scalar(ufl.dot(u_sol, normal) * ds(config.TAG_FACET_WALL))
    report.require("boundary", abs(wall_flux) < 1e-12 * abs(result["q_total_m2_per_s"]),
                   f"no flux through the closed boundary ({wall_flux:+.3e} m^2/s)",
                   wall_flux)

    wall_file = config.COLLOCATION_DIR / "boundaries_wall.npy"
    if wall_file.exists():
        pts, cells = locate(domain, np.load(wall_file))
        located = cells >= 0
        sampled = np.zeros(len(pts))
        if located.any():
            sampled[located] = np.linalg.norm(
                u_sol.eval(pts[located], cells[located]).reshape(-1, 2), axis=1)
        worst = float(sampled.max()) if len(sampled) else 0.0
        report.require("boundary", located.all(),
                       f"every wall collocation point lies in a cell "
                       f"({int((~located).sum())} unlocated)", int((~located).sum()))
        report.require("boundary", worst / peak < WALL_POINT_SLIP_TOLERANCE,
                       f"no-slip holds at the wall collocation points: worst "
                       f"{worst * 1e6:.3e} um/s = {worst / peak:.2e} of peak",
                       worst / peak)

    for name, tag in (("portal|sinusoid", config.TAG_INTERFACE_PV_SIN),
                      ("artery|sinusoid", config.TAG_INTERFACE_HA_SIN),
                      ("sinusoid|central", config.TAG_INTERFACE_SIN_CV)):
        length = solver.assemble_scalar(ufl.avg(1.0) * dS(tag))
        if length <= 0:
            report.warn("interface", f"{name}: no interior facets tagged")
            continue
        jump_u = math.sqrt(solver.assemble_scalar(
            ufl.dot(ufl.jump(u_sol), ufl.jump(u_sol)) * dS(tag)) / length)
        jump_p = math.sqrt(solver.assemble_scalar(
            ufl.jump(p_sol) ** 2 * dS(tag)) / length)
        report.require("interface", jump_u / peak < INTERFACE_TOLERANCE,
                       f"{name}: velocity jump {jump_u / peak:.2e} of peak", jump_u / peak)
        report.require("interface", jump_p < INTERFACE_TOLERANCE * abs(
            result["portal_to_central_pa"]),
                       f"{name}: pressure jump {jump_p:.3e} Pa", jump_p)

    source = fem.Function(fem.functionspace(domain, ("DG", 0)))
    for tag, value in result["source_terms_per_s"].items():
        source.x.array[cell_tags.find(int(tag))] = value
    identity = ufl.Identity(2)
    stress = (config.MU_VAL * ufl.grad(u_sol)
              - p_sol * identity
              + config.GRAD_DIV_GAMMA * (ufl.div(u_sol) - source) * identity)

    stress_scale = max(abs(result["portal_to_central_pa"]), 1e-30)
    for name, tag in (("portal|sinusoid", config.TAG_INTERFACE_PV_SIN),
                      ("artery|sinusoid", config.TAG_INTERFACE_HA_SIN),
                      ("sinusoid|central", config.TAG_INTERFACE_SIN_CV),
                      ("portal trunk", config.TAG_INTERFACE_PV_TRUNK),
                      ("artery trunk", config.TAG_INTERFACE_HA_TRUNK)):
        length = solver.assemble_scalar(ufl.avg(1.0) * dS(tag))
        if length <= 0:
            report.warn("traction", f"{name}: no interior facets tagged")
            continue
        jump = ufl.jump(stress, normal)
        residual = math.sqrt(solver.assemble_scalar(ufl.dot(jump, jump) * dS(tag)) / length)
        relative = residual / stress_scale
        report.require("traction", relative < TRACTION_TOLERANCE,
                       f"{name}: normal traction jump {residual:.3e} Pa = "
                       f"{relative:.2e} of the stress scale", relative)

    # direction
    ordering = [("portal", result["portal_to_central_pa"]),
                ("artery", result["artery_to_central_pa"]),
                ("sinusoid", result["sinusoidal_bed_pa"]),
                ("central", 0.0)]
    descending = all(ordering[i][1] > ordering[i + 1][1] for i in range(1, len(ordering) - 1))
    report.require("direction", descending,
                   "pressure falls portal/artery -> sinusoid -> central vein: "
                   + " > ".join(f"{n}={v:.1f}Pa" for n, v in ordering))
    report.require("direction", result["prescribed_flow"]["central"] < 0
                   < result["prescribed_flow"]["portal"],
                   "flow enters at the trunks and leaves at the vein")
    # reversed flow would re-enter the bed through the vein interface
    for name, tag in (("portal", config.TAG_CELL_PV_TRUNK),
                      ("artery", config.TAG_CELL_HA_TRUNK)):
        report.require("direction", sources[tag] > 0, f"{name} trunk is a source")
    report.require("direction", sources[config.TAG_CELL_CV] < 0, "central vein is a sink")


def strong_form_residual(result, solution, manifest, report):
    u_sol, p_sol = solution.u, solution.p
    domain, cell_tags = solution.domain, solution.cell_tags
    source = fem.Function(fem.functionspace(domain, ("DG", 0)))
    alpha = fem.Function(fem.functionspace(domain, ("DG", 0)))
    for tag, value in result["source_terms_per_s"].items():
        source.x.array[cell_tags.find(int(tag))] = value
    alpha.x.array[cell_tags.find(config.TAG_CELL_SINUSOID)] = \
        config.MU_VAL / result["permeability_m2"]

    terms = {
        "convection": config.RHO_VAL * ufl.grad(u_sol) * u_sol,
        "viscous": -config.MU_VAL * ufl.div(ufl.grad(u_sol)),
        "pressure": ufl.grad(p_sol),
        "drag": alpha * u_sol,
    }
    stabilisation = {
        "grad_div": -config.GRAD_DIV_GAMMA * ufl.grad(ufl.div(u_sol) - source),
    }
    continuity = ufl.div(u_sol) - source

    degree = result["velocity_degree"]
    Vr = fem.functionspace(domain, ("DG", RESIDUAL_SPACE_DEGREE, (2,)))
    Sr = fem.functionspace(domain, ("DG", RESIDUAL_SPACE_DEGREE))
    term_functions = {}
    for name, expression in {**terms, **stabilisation}.items():
        f = fem.Function(Vr)
        f.interpolate(fem.Expression(expression, Vr.element.interpolation_points))
        term_functions[name] = f
    r_con = fem.Function(Sr)
    r_con.interpolate(fem.Expression(continuity, Sr.element.interpolation_points))

    rows = {}
    for group in ("domains", "interfaces", "boundaries"):
        for name, info in manifest[group].items():
            pts_um = np.load(config.COLLOCATION_DIR / info["file"])
            pts, cells = locate(domain, pts_um)
            ok = cells >= 0
            if not ok.any():
                continue
            evaluated = {n: f.eval(pts[ok], cells[ok]).reshape(-1, 2)
                         for n, f in term_functions.items()}
            physical = {n: v for n, v in evaluated.items() if n in terms}
            total = sum(physical.values())
            stabilised = total + sum(evaluated[n] for n in stabilisation)
            m = np.linalg.norm(total, axis=1)
            m_stab = np.linalg.norm(stabilised, axis=1)
            magnitudes = np.stack([np.linalg.norm(v, axis=1) for v in physical.values()])
            scale = np.maximum(magnitudes.max(axis=0), 1e-30)
            relative = m / scale
            c = np.abs(r_con.eval(pts[ok], cells[ok]).reshape(-1))
            rows[f"{group}/{name}"] = {
                "n_points": int(ok.sum()),
                "momentum_residual_median": float(np.median(m)),
                "momentum_residual_p95": float(np.percentile(m, 95)),
                "momentum_relative_median": float(np.median(relative)),
                "momentum_relative_p95": float(np.percentile(relative, 95)),
                "momentum_stabilised_residual_median": float(np.median(m_stab)),
                "momentum_stabilised_relative_median": float(np.median(m_stab / scale)),
                "momentum_stabilised_relative_p95": float(np.percentile(m_stab / scale, 95)),
                "dominant_term_median": {n: float(np.median(np.linalg.norm(v, axis=1)))
                                         for n, v in evaluated.items()},
                "continuity_residual_median": float(np.median(c)),
                "continuity_residual_p95": float(np.percentile(c, 95)),
            }
    worst = max(r["momentum_relative_p95"] for r in rows.values())
    worst_stab = max(r["momentum_stabilised_relative_p95"] for r in rows.values())
    report.add("residual_floor", "INFO",
               f"strong-form momentum residual floor at velocity degree {degree}: "
               f"p95 is {worst:.2e} of the dominant term against the target PDE, "
               f"{worst_stab:.2e} against the stabilised PDE the solver solves",
               worst)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=float, required=True)
    parser.add_argument("--compare-degree", action="store_true",
                        help="Also solve at P3/P2 and compare the residual floor")
    parser.add_argument("--degree", type=int, default=2,
                        help="Velocity element degree for the Gate 3 solve "
                             "(2 = production P2/P1)")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    manifest_path = config.COLLOCATION_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text())

    report = Report()
    print(f"Solving at K = {args.k:.4e} m^2, P{args.degree}/P{args.degree - 1} ...")
    result, solution = solver.solve(args.k, verbose=False, velocity_degree=args.degree)
    gate3(result, solution, report)
    residuals = strong_form_residual(result, solution, manifest, report)

    out = {"permeability_m2": args.k, "gate3": report.entries,
           "velocity_degree": args.degree, "diagnostics": result,
           "residual_floor_p2p1": residuals, "provenance": config.provenance()}

    print("\n--- Gate 3 ---")
    current = None
    for entry in report.entries:
        if entry["check"] != current:
            current = entry["check"]
            print(f"\n{current}:")
        print(f"  [{entry['status']}] {entry['message']}")

    print("\n--- strong-form residual at the collocation points (P2/P1) ---")
    print(f"  {'region':28s} {'n':>6s} {'|R_mom|/|dominant| med':>23s} {'p95':>10s} "
          f"{'|div u - s| med':>16s}")
    for name, r in residuals.items():
        print(f"  {name:28s} {r['n_points']:6d} {r['momentum_relative_median']:23.3e} "
              f"{r['momentum_relative_p95']:10.3e} {r['continuity_residual_median']:16.3e}")

    if args.compare_degree:
        print("\nSolving at P3/P2 to see whether element order lowers the floor ...")
        result3, solution3 = solver.solve(args.k, verbose=False, velocity_degree=3)
        report3 = Report()
        residuals3 = strong_form_residual(result3, solution3, manifest, report3)
        out["residual_floor_p3p2"] = residuals3
        out["p3p2_result"] = {k: v for k, v in result3.items() if not isinstance(v, dict)}
        print(f"  {'region':28s} {'P2/P1 abs':>12s} {'P3/P2 abs':>12s} "
              f"{'P2/P1 rel':>11s} {'P3/P2 rel':>11s} {'abs gain':>9s}")
        for name in residuals:
            a = residuals[name]["momentum_residual_median"]
            b = residuals3.get(name, {}).get("momentum_residual_median", float("nan"))
            ar = residuals[name]["momentum_relative_median"]
            br = residuals3.get(name, {}).get("momentum_relative_median", float("nan"))
            print(f"  {name:28s} {a:12.3e} {b:12.3e} {ar:11.3e} {br:11.3e} "
                  f"{a / b if b else float('nan'):9.2f}")
        print(f"\n  P2/P1 velocity dofs: {result['n_velocity_dofs']}, "
              f"P3/P2: {result3['n_velocity_dofs']} "
              f"({result3['n_velocity_dofs'] / result['n_velocity_dofs']:.2f}x)")
        print(f"  portal-central gradient  P2/P1 {result['portal_to_central_mmhg']:.5f} mmHg"
              f"   P3/P2 {result3['portal_to_central_mmhg']:.5f} mmHg")

    n_fail, n_warn = len(report.failed), len(report.warned)
    print(f"\nGate 3: {len(report.entries) - n_fail - n_warn} passed, "
          f"{n_warn} warned, {n_fail} failed")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2) + "\n")
        print(f"JSON written to: {args.json}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
