# Tests whether k can be identified without inlet pressure observations

import argparse, io, contextlib, json, math, time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _harness
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"

# Which of (u, v, p) each inlet observes; velocity is always kept
ARMS = {
    "A_baseline":      {"artery": (True, True, True),  "portal": (True, True, True)},
    "B_velocity_only": {"artery": (True, True, False), "portal": (True, True, False)},
    "C_portal_p_only": {"artery": (True, True, False), "portal": (True, True, True)},
    "D_artery_p_only": {"artery": (True, True, True),  "portal": (True, True, False)},
}


MMHG_PER_DYN_CM2 = 1.0 / 1333.22


def exact_hvpg(ns, nets):
    m = {}
    for did in (3, 4):
        with torch.no_grad():
            m[did] = nets[did](ns["DOMAIN_SOURCES"][did].xyt)[2].mean().item()
    return (m[3] - m[4]) * MMHG_PER_DYN_CM2


def run_arm(ns, arm, adam_epochs, lbfgs_iters, seed, probe_every):
    torch.manual_seed(seed)
    nets, _ = ns["build_networks"]()
    log10_K = torch.tensor([0.0], requires_grad=True, device=ns["device"])

    # inlet_1 is the hepatic artery trunk, inlet_2 the portal trunk
    masks = ARMS[arm]
    for name, _dom, sampler in ns["SPARSE_DATA_SOURCES"]:
        if name == "inlet_1":
            sampler.component_mask = masks["artery"]
        elif name == "inlet_2":
            sampler.component_mask = masks["portal"]

    t0 = time.time()
    hist_adam = ns["train_xpinn"](nets, log10_K, epochs=adam_epochs, seed=seed,
                                  log_every=probe_every)
    traj = [{"phase": "adam", "epoch": h["epoch"], "log10_K_cm2": math.log10(h["K"])}
            for h in hist_adam]
    print(f"    [{arm}] adam done   log10_K={log10_K.item():+.4f}", flush=True)

    # Short L-BFGS polish after Adam
    if lbfgs_iters:
        hist_l = ns["train_xpinn_lbfgs"](nets, log10_K, max_iter=lbfgs_iters,
                                         start_epoch=adam_epochs, seed=seed)
        for h in (hist_l or []):
            if "K" in h and "epoch" in h:
                traj.append({"phase": "lbfgs", "epoch": h["epoch"],
                             "log10_K_cm2": math.log10(h["K"])})
        print(f"    [{arm}] lbfgs done  log10_K={log10_K.item():+.4f}", flush=True)

    k_cm2 = 10.0 ** log10_K.item()
    gt_log10 = math.log10(ns["K_GT_CM2"])
    with contextlib.redirect_stdout(io.StringIO()):
        hvpg = exact_hvpg(ns, nets)
        hvpg_cfd, _, _ = ns["estimate_hvpg_from_cfd_ground_truth"]()
    cfg = ns["cfg"]

    return {
        "arm": arm, "masks": {k: list(v) for k, v in masks.items()},
        "adam_epochs": adam_epochs, "lbfgs_iters": lbfgs_iters, "seed": seed,
        "log10_K_final": log10_K.item(), "log10_K_gt": gt_log10,
        "log10_K_abs_err": abs(log10_K.item() - gt_log10),
        "K_cm2": k_cm2, "K_m2": k_cm2 / cfg.M2_TO_CM2,
        "K_gt_m2": ns["K_GT_M2"],
        "K_ratio_to_gt": k_cm2 / ns["K_GT_CM2"],

        # whether k ended up on the upper edge of its prior
        "on_upper_fence": abs(log10_K.item() - cfg.K_LOG10_HI) < 0.05,
        "prior_bounds": [cfg.K_LOG10_LO, cfg.K_LOG10_HI],
        "hvpg_xpinn_mmhg": hvpg, "hvpg_cfd_mmhg": hvpg_cfd,
        "hvpg_abs_err_mmhg": abs(hvpg - hvpg_cfd),
        "wall_time_s": time.time() - t0, "trajectory": traj,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", default=str(ROOT / "data/dataset/hepatic_xpinn_grad03.npz"))
    ap.add_argument("--adam-epochs", type=int, default=25000)
    ap.add_argument("--lbfgs-iters", type=int, default=2000)
    ap.add_argument("--probe-every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--out", default=None,
                    help="results JSON name in results/ (default inlet_pressure_ablation.json)")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"loading {Path(args.npz).name}", flush=True)
    ns = _harness.load(args.npz)
    print(f"  K_gt = {ns['K_GT_M2']:.6e} m^2   device = {ns['device']}", flush=True)
    print(f"  budget per arm: {args.adam_epochs} adam + {args.lbfgs_iters} lbfgs\n", flush=True)

    results = []
    for arm in args.arms:
        print(f"=== {arm}  inlets: artery={ARMS[arm]['artery']} portal={ARMS[arm]['portal']}",
              flush=True)
        point = Path(args.npz).stem.replace("hepatic_xpinn_", "")
        tag = f"inlet_{arm}_s{args.seed}" if args.out is None else f"inlet_{point}_{arm}_s{args.seed}"
        ns["cfg"].CHECKPOINT_DIR = str(OUT / "checkpoints" / tag)
        r = run_arm(ns, arm, args.adam_epochs, args.lbfgs_iters, args.seed, args.probe_every)
        results.append(r)
        print(f"    -> K = {r['K_m2']:.4e} m^2  ({r['K_ratio_to_gt']:.3g}x gt)   "
              f"|dlog10K| = {r['log10_K_abs_err']:.3f}   "
              f"HVPG err = {r['hvpg_abs_err_mmhg']:.3f} mmHg   "
              f"fence={r['on_upper_fence']}\n", flush=True)

    payload = {"dataset": Path(args.npz).name, "K_gt_m2": ns["K_GT_M2"], "arms": results}
    out_json = OUT / (args.out or "inlet_pressure_ablation.json")
    out_json.write_text(json.dumps(payload, indent=2))
    print("written:", out_json)

    print(f"\n{'arm':18s} {'K (m^2)':>12s} {'K/K_gt':>9s} {'|dlog10K|':>10s} "
          f"{'HVPG err':>9s} {'fence':>6s}")
    for r in results:
        print(f"{r['arm']:18s} {r['K_m2']:12.4e} {r['K_ratio_to_gt']:9.3g} "
              f"{r['log10_K_abs_err']:10.3f} {r['hvpg_abs_err_mmhg']:8.3f}  "
              f"{str(r['on_upper_fence']):>6s}")


if __name__ == "__main__":
    main()
