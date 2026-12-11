import argparse, json, math, time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ablation"))
import _harness
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
POINTS = ["grad03", "grad06", "grad10", "grad12"]


def run_one(npz, seed, adam_epochs, lbfgs_iters, probe_every):
    ns = _harness.load(str(npz))
    tag = f"{npz.stem.replace('hepatic_xpinn_', '')}_seed{seed}"
    ns["cfg"].CHECKPOINT_DIR = str(OUT / "checkpoints" / tag)   # one folder per run

    torch.manual_seed(seed)
    nets, _ = ns["build_networks"]()
    log10_K = torch.tensor([0.0], requires_grad=True, device=ns["device"])
    gt_log10 = math.log10(ns["K_GT_CM2"])
    t0 = time.time()

    ns["train_xpinn"](nets, log10_K, epochs=adam_epochs, seed=seed, log_every=probe_every)
    after_adam = log10_K.item()
    hv_adam, _, _ = ns["estimate_hvpg"](nets)

    ns["train_xpinn_lbfgs"](nets, log10_K, max_iter=lbfgs_iters,
                            start_epoch=adam_epochs, seed=seed)
    after_lbfgs = log10_K.item()
    hv_lbfgs, _, _ = ns["estimate_hvpg"](nets)
    hv_cfd, _, _ = ns["estimate_hvpg_from_cfd_ground_truth"]()

    cfg = ns["cfg"]
    def pack(log10_k, hv):
        k_cm2 = 10.0 ** log10_k
        return {"log10_K": log10_k, "K_m2": k_cm2 / cfg.M2_TO_CM2,
                "K_ratio_to_gt": k_cm2 / ns["K_GT_CM2"],
                "log10_K_abs_err": abs(log10_k - gt_log10),
                "hvpg_mmhg": hv, "hvpg_abs_err_mmhg": abs(hv - hv_cfd),
                "on_upper_fence": abs(log10_k - cfg.K_LOG10_HI) < 0.05}

    return {"point": npz.stem.replace("hepatic_xpinn_", ""), "seed": seed,
            "K_gt_m2": ns["K_GT_M2"], "log10_K_gt": gt_log10,
            "hvpg_cfd_mmhg": hv_cfd,
            "after_adam": pack(after_adam, hv_adam),
            "after_lbfgs": pack(after_lbfgs, hv_lbfgs),
            "adam_epochs": adam_epochs, "lbfgs_iters": lbfgs_iters,
            "wall_time_s": time.time() - t0}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--points", nargs="+", default=POINTS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--adam-epochs", type=int, default=25000)
    ap.add_argument("--lbfgs-iters", type=int, default=2000)
    ap.add_argument("--probe-every", type=int, default=5000)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    out_json = OUT / "sweep_datasets.json"
    results = json.loads(out_json.read_text())["runs"] if out_json.exists() else []
    done = {(r["point"], r["seed"]) for r in results}

    for point in args.points:
        npz = ROOT / "data" / "dataset" / f"hepatic_xpinn_{point}.npz"
        for seed in args.seeds:
            if (point, seed) in done:
                print(f"skip {point} seed{seed} (already in {out_json.name})", flush=True)
                continue
            print(f"\n=== {point}  seed {seed} ===", flush=True)
            r = run_one(npz, seed, args.adam_epochs, args.lbfgs_iters, args.probe_every)
            results.append(r)
            out_json.write_text(json.dumps({"runs": results}, indent=2))   # save after every run
            a, l = r["after_adam"], r["after_lbfgs"]
            print(f"    -> adam:  K={a['K_m2']:.4e} ({a['K_ratio_to_gt']:.3g}x)  "
                  f"HVPG err={a['hvpg_abs_err_mmhg']:.3f}", flush=True)
            print(f"    -> lbfgs: K={l['K_m2']:.4e} ({l['K_ratio_to_gt']:.3g}x)  "
                  f"HVPG err={l['hvpg_abs_err_mmhg']:.3f}", flush=True)

    print(f"\n{'point':8s} {'seed':>4s} {'K/Kgt adam':>11s} {'K/Kgt lbfgs':>12s} "
          f"{'HVPG err adam':>14s} {'HVPG err lbfgs':>15s}")
    for r in results:
        print(f"{r['point']:8s} {r['seed']:4d} {r['after_adam']['K_ratio_to_gt']:11.3g} "
              f"{r['after_lbfgs']['K_ratio_to_gt']:12.3g} "
              f"{r['after_adam']['hvpg_abs_err_mmhg']:14.3f} "
              f"{r['after_lbfgs']['hvpg_abs_err_mmhg']:15.3f}")


if __name__ == "__main__":
    main()
