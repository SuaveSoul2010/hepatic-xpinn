# Retrains the XPINN with div(u) = s instead of div(u) = 0

import argparse, json, math, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ablation"))
import _harness
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"


def install_source_pde_loss(ns, npz_path):
    inner = np.load(npz_path, allow_pickle=True)["data"].item()
    name_by_id = {1: "artery", 2: "portal", 3: "sinusoid", 4: "central"}
    src = {}
    for did, nm in name_by_id.items():
        s = np.asarray(inner["domains"][nm]["source_per_s"], dtype=np.float32).reshape(-1, 1)
        assert len(s) == ns["DOMAIN_SOURCES"][did].xyt.shape[0], "source/point misalignment"
        src[did] = torch.tensor(s, device=ns["device"])

    cfg, pde_residual = ns["cfg"], ns["pde_residual"]
    DOMAIN_SOURCES = ns["DOMAIN_SOURCES"]

    def pde_loss(nets, log10_K, n_coll, generator=None, points=None):
        K = torch.pow(10.0, log10_K)
        per_domain = {}
        for did, net in nets.items():
            pc = DOMAIN_SOURCES[did]
            n_av = pc.xyt.shape[0]
            if n_coll >= n_av:
                xyt, s = pc.xyt, src[did]
            else:
                idx = torch.randint(0, n_av, (n_coll,), generator=generator)
                xyt, s = pc.xyt[idx], src[did][idx]
            f_mass, f_x, f_y = pde_residual(did, net, xyt, cfg.RHO, cfg.MU, K=K,
                                            grad_div_gamma=cfg.GRAD_DIV_GAMMA)
            f_mass = f_mass - s                      # div(u) = s instead of 0
            per_domain[did] = ((f_mass / cfg.MASS_RESIDUAL_SCALE).pow(2)
                               + (f_x / cfg.MOMENTUM_RESIDUAL_SCALE).pow(2)
                               + (f_y / cfg.MOMENTUM_RESIDUAL_SCALE).pow(2)).mean()
        return sum(per_domain.values()), per_domain

    ns["pde_loss"] = pde_loss


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--point", default="grad03")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=25000)
    ap.add_argument("--probe-every", type=int, default=5000)
    args = ap.parse_args()

    npz = ROOT / "data" / "dataset" / f"hepatic_xpinn_{args.point}.npz"
    OUT.mkdir(parents=True, exist_ok=True)
    ns = _harness.load(str(npz))
    ns["cfg"].CHECKPOINT_DIR = str(OUT / "checkpoints" / f"src_{args.point}_seed{args.seed}")
    install_source_pde_loss(ns, npz)
    print(f"div(u)=s enabled | {args.point} seed {args.seed} | K_gt={ns['K_GT_M2']:.4e} m^2",
          flush=True)

    torch.manual_seed(args.seed)
    nets, _ = ns["build_networks"]()
    log10_K = torch.tensor([0.0], requires_grad=True, device=ns["device"])
    t0 = time.time()
    ns["train_xpinn"](nets, log10_K, epochs=args.epochs, seed=args.seed,
                      log_every=args.probe_every)
    hv, _, _ = ns["estimate_hvpg"](nets)
    hv_cfd, _, _ = ns["estimate_hvpg_from_cfd_ground_truth"]()

    k_cm2 = 10.0 ** log10_K.item()
    res = {"point": args.point, "seed": args.seed, "epochs": args.epochs,
           "continuity": "div(u)=s",
           "K_m2": k_cm2 / ns["cfg"].M2_TO_CM2, "K_gt_m2": ns["K_GT_M2"],
           "K_ratio_to_gt": k_cm2 / ns["K_GT_CM2"],
           "log10_K_abs_err": abs(log10_K.item() - math.log10(ns["K_GT_CM2"])),
           "hvpg_mmhg": hv, "hvpg_cfd_mmhg": hv_cfd,
           "hvpg_abs_err_mmhg": abs(hv - hv_cfd), "wall_time_s": time.time() - t0}
    (OUT / f"source_term_test_{args.point}_seed{args.seed}.json").write_text(json.dumps(res, indent=2))
    print(f"\n  div(u)=s : K={res['K_ratio_to_gt']:.2f}x gt   "
          f"HVPG err={res['hvpg_abs_err_mmhg']:.3f} mmHg")
    print("  compare against the div(u)=0 sweep run for the same point/seed.")


if __name__ == "__main__":
    main()
