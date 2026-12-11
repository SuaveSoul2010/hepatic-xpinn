import argparse, json, subprocess, sys, time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
CFD = ROOT / "src" / "CFD" / "synthetic"
sys.path.insert(0, str(CFD))
import config, solve_flow, validate

OUT = Path(__file__).resolve().parent / "results"
MMHG_PER_PA = 1.0 / 133.322
SEED_ARTERY_INLET, SEED_PORTAL_INLET, SEED_OUTLET = 0, 1, 3     # = common.py
N_INLET, N_OUTLET = 20, 50
LOG10_K_BOUNDS = (-18.0, -10.0)    # m^2, = the XPINN's K_LOG10_LO/HI (-14, -6) in cm^2
BAD_MISFIT = 1e30


def use_mesh(factor):
    """Point config.MSH_PATH at a mesh `factor` times coarser, generating it once."""
    if factor == 1.0:
        return
    path = config.MESH_DIR / f"hepatic_lobule_multisurface_lcx{factor:g}.msh"
    if not path.exists():
        code = (
            "import sys; sys.path.insert(0, %r); import config, lobule_gmsh\n"
            "f = %r\n"
            "config.MESH_LC_COARSE *= f; config.MESH_LC_FINE *= f\n"
            "config.MESH_LC_SINUSOID_WALL *= f; config.MESH_LC_SOURCE_EDGE *= f\n"
            "config.MSH_PATH = config.MESH_DIR / %r\n"
            "config.MESH_VTK_PATH = config.MSH_PATH.with_suffix('.vtk')\n"
            "lobule_gmsh.build()\n") % (str(CFD), factor, path.name)
        subprocess.run([sys.executable, "-c", code], check=True, stdout=subprocess.DEVNULL)
    config.MSH_PATH = path


def subsample_idx(block, n, seed):
    return np.random.default_rng(seed).choice(len(block["xy"]), size=n, replace=False)


def load(point):
    raw = np.load(ROOT / "data" / "dataset" / f"hepatic_xpinn_{point}.npz", allow_pickle=True)
    d = raw["data"].item()
    blocks = [("ha", d["interfaces"]["artery_trunk"], N_INLET, SEED_ARTERY_INLET, True),
              ("pv", d["interfaces"]["portal_trunk"], N_INLET, SEED_PORTAL_INLET, True),
              ("cv", d["domains"]["central"], N_OUTLET, SEED_OUTLET, False)]
    obs = []
    for name, blk, n, seed, has_p in blocks:
        i = subsample_idx(blk, n, seed)
        obs.append(dict(name=name, xy=np.asarray(blk["xy"])[i], u=np.asarray(blk["u_gt"])[i],
                        p=np.asarray(blk["p_gt"]).reshape(-1)[i] if has_p else None))
    so = d["sparse_observations"]
    sd = (float(np.asarray(so["u_noise_std"])), float(np.asarray(so["p_noise_std"])))
    dom = d["domains"]
    scpg_true = (float(np.asarray(dom["sinusoid"]["p_gt"]).mean())
                 - float(np.asarray(dom["central"]["p_gt"]).mean())) * MMHG_PER_PA
    scpg_pts = (np.asarray(dom["sinusoid"]["xy"]), np.asarray(dom["central"]["xy"]))
    return obs, sd, scpg_true, scpg_pts, float(np.asarray(raw["K_gt"]).squeeze())


def observed_vector(obs, sd, mult, seed):
    """Stack the observations, scaled by the noise sd, with noise added."""
    rng = np.random.default_rng(1000 + seed)
    parts = []
    for o in obs:
        parts.append((o["u"].ravel() + rng.normal(0, sd[0] * mult, o["u"].size)) / sd[0])
        if o["p"] is not None:
            parts.append((o["p"] + rng.normal(0, sd[1] * mult, o["p"].size)) / sd[1])
    return np.concatenate(parts)


def evaluate(sol, xy, require_all):
    """Field values at points; on a coarser mesh a few curved-wall points can fall
    just outside, which is allowed only for the SCPG averages."""
    pts, cells = validate.locate(sol.domain, xy)
    ok = cells >= 0
    if require_all and not ok.all():
        raise ValueError(f"{(~ok).sum()} observation points outside the mesh")
    u = sol.u.eval(pts[ok], cells[ok]).reshape(-1, 2)
    p = sol.p.eval(pts[ok], cells[ok]).reshape(-1)
    return u, p


class Forward:
    """FE solve at (K, portal fraction) and total flow Q0, sampled at the observation
    points; cached, so variants and noise draws share solves."""

    def __init__(self, obs, sd, scpg_pts):
        self.obs, self.sd, self.scpg_pts, self.n = obs, sd, scpg_pts, 0
        self.cache = {}

    def __call__(self, log10_k, portal_fraction=config.PORTAL_FLOW_FRACTION):
        key = (round(float(log10_k), 9), portal_fraction)
        if key in self.cache:
            return self.cache[key]
        self.n += 1
        try:
            _, sol = solve_flow.solve(10.0 ** log10_k, portal_fraction=portal_fraction,
                                      verbose=False)
        except Exception as exc:          # solver failure far from the data: reject the point
            print(f"    solve failed at log10K={log10_k:.3f}: {exc}", flush=True)
            self.cache[key] = None
            return None
        parts = []
        for o in self.obs:
            u, p = evaluate(sol, o["xy"], require_all=True)
            parts.append(u.ravel() / self.sd[0])
            if o["p"] is not None:
                parts.append(p / self.sd[1])
        _, p_s = evaluate(sol, self.scpg_pts[0], require_all=False)
        _, p_c = evaluate(sol, self.scpg_pts[1], require_all=False)
        out = (np.concatenate(parts), (p_s.mean() - p_c.mean()) * MMHG_PER_PA)
        self.cache[key] = out
        return out


def profile(fwd, y, variant, lk):
    """Misfit at log10 K with the flow parameters profiled out; returns (misfit, flow
    coefficients, SCPG at those flows)."""
    if variant == "fitted_flows":
        a, b = fwd(lk, 1.0), fwd(lk, 0.0)                 # portal-only, artery-only
        if a is None or b is None:
            return BAD_MISFIT, None, None
        A = np.stack([a[0], b[0]], 1)
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        return float(np.sum((y - A @ c) ** 2)), c.tolist(), float(c[0] * a[1] + c[1] * b[1])
    f = fwd(lk)
    if f is None:
        return BAD_MISFIT, None, None
    phi, scpg = f
    s = 1.0 if variant == "known_flow" else float(phi @ y / (phi @ phi))
    return float(np.sum((y - s * phi) ** 2)), [s], s * scpg


def fit(fwd, y, variant):
    t0, n0 = time.time(), fwd.n
    r = minimize_scalar(lambda lk: profile(fwd, y, variant, lk)[0], bounds=LOG10_K_BOUNDS,
                        method="bounded", options={"xatol": 1e-5})
    m0, coef, scpg = profile(fwd, y, variant, r.x)
    h = 0.01      # 1-sigma from the profile curvature: chi2 ~ m0 + (x - x0)^2 / sigma^2
    mp, mm = profile(fwd, y, variant, r.x + h)[0], profile(fwd, y, variant, r.x - h)[0]
    curv = (mp + mm - 2 * m0) / h ** 2
    sigma = float(np.sqrt(2.0 / curv)) if curv > 0 else float("nan")
    return dict(log10_K=float(r.x), log10_K_sigma=sigma, flow_coef=coef, scpg_mmhg=scpg,
                chi2_per_obs=m0 / len(y), solves=fwd.n - n0, wall_time_s=time.time() - t0)


def scan(fwd, y, step):
    """Known-flow misfit on a grid over the whole prior range: count local minima."""
    grid = np.arange(LOG10_K_BOUNDS[0], LOG10_K_BOUNDS[1] + 1e-9, step)
    vals = np.array([profile(fwd, y, "known_flow", g)[0] for g in grid])
    interior = [i for i in range(1, len(grid) - 1) if vals[i] < vals[i - 1] and vals[i] < vals[i + 1]]
    return dict(log10_K=grid.tolist(), misfit=vals.tolist(), n_local_minima=len(interior),
                argmin_log10_K=float(grid[int(np.argmin(vals))]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--points", nargs="+", default=["grad03", "grad06", "grad10", "grad12"])
    ap.add_argument("--noise", nargs="+", type=float, default=[0.0, 1.0, 2.0])
    ap.add_argument("--noise-seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--variants", nargs="+", default=["known_flow", "fitted_flow", "fitted_flows"])
    ap.add_argument("--mesh-factor", type=float, default=1.0,
                    help="invert on a mesh this many times coarser than the data's (1 = same mesh)")
    ap.add_argument("--scan-step", type=float, default=0.5, help="log10 K grid step; 0 to skip")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    use_mesh(args.mesh_factor)
    out_name = args.out or ("fem_baseline.json" if args.mesh_factor == 1.0
                            else f"fem_baseline_mesh{args.mesh_factor:g}x.json")
    jf = OUT / out_name
    state = json.loads(jf.read_text()) if jf.exists() else {"runs": [], "scans": {}}
    state.update(mesh=str(config.MSH_PATH.name), mesh_factor=args.mesh_factor,
                 log10_K_bounds_m2=LOG10_K_BOUNDS)
    done = {(r["point"], r["variant"], r["noise_mult"], r["noise_seed"]) for r in state["runs"]}

    for point in args.points:
        obs, sd, scpg_true, scpg_pts, k_true = load(point)
        fwd = Forward(obs, sd, scpg_pts)
        if args.scan_step > 0 and point not in state["scans"]:
            s = scan(fwd, observed_vector(obs, sd, 0.0, 0), args.scan_step)
            state["scans"][point] = s
            jf.write_text(json.dumps(state, indent=2))
            print(f"{point} scan: argmin log10K {s['argmin_log10_K']:.1f} "
                  f"(true {np.log10(k_true):.2f}), {s['n_local_minima']} interior local minima",
                  flush=True)
        for mult in args.noise:
            for seed in (args.noise_seeds if mult > 0 else [0]):
                y = observed_vector(obs, sd, mult, seed)
                for variant in args.variants:
                    if (point, variant, mult, seed) in done:
                        continue
                    r = fit(fwd, y, variant)
                    k_pred = 10.0 ** r["log10_K"]
                    row = dict(point=point, variant=variant, noise_mult=mult, noise_seed=seed,
                               K_true_m2=k_true, K_pred_m2=k_pred,
                               K_rel_err_pct=100 * abs(k_pred / k_true - 1),
                               K_dex=abs(float(np.log10(k_pred / k_true))),
                               K_1sigma_pct=100 * (10 ** r["log10_K_sigma"] - 1),
                               scpg_true_mmhg=scpg_true, scpg_pred_mmhg=r["scpg_mmhg"],
                               scpg_rel_err_pct=100 * abs(r["scpg_mmhg"] / scpg_true - 1),
                               flow_coef=r["flow_coef"], chi2_per_obs=r["chi2_per_obs"],
                               solves=r["solves"], wall_time_s=r["wall_time_s"])
                    state["runs"].append(row)
                    jf.write_text(json.dumps(state, indent=2))
                    print(f"{point} {variant:12s} noise {mult:.0f}x s{seed}: "
                          f"K err {row['K_rel_err_pct']:.3f}% (1-sigma {row['K_1sigma_pct']:.2f}%)  "
                          f"SCPG err {row['scpg_rel_err_pct']:.3f}%  flows {row['flow_coef']}  "
                          f"{row['solves']} solves  {row['wall_time_s']/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
