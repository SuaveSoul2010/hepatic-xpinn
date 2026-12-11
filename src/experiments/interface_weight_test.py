# Retrains the XPINN with different interface-loss weights

import argparse, json, math, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ablation"))
import _harness
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
MM = 1.0 / 1333.22


def install_weighted_interface(ns, p_weight):
    cfg = ns["cfg"]; SRC = ns["INTERFACE_SOURCES"]

    def interface_loss(nets, n_interface, generator=None, points=None):
        per = {}
        for name, a, b, sampler in SRC:
            xyt = points[name] if points is not None else sampler(n_interface, generator=generator)
            ua, va, pa = nets[a](xyt); ub, vb, pb = nets[b](xyt)
            per[name] = (((ua - ub) / cfg.U_REF_CM_S).pow(2).mean()
                         + ((va - vb) / cfg.U_REF_CM_S).pow(2).mean()
                         + p_weight * ((pa - pb) / cfg.P_REF_DYN_CM2).pow(2).mean())
        return sum(per.values()), per

    ns["interface_loss"] = interface_loss


def exact_hvpg(ns, nets):
    m = {}
    for did in (3, 4):
        with torch.no_grad():
            m[did] = nets[did](ns["DOMAIN_SOURCES"][did].xyt)[2].mean().item()
    return (m[3] - m[4]) * MM


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--point", default="grad10")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50000)
    ap.add_argument("--arms", nargs="+", default=["iface_p10", "lambda10"])
    ap.add_argument("--probe-every", type=int, default=10000)
    args = ap.parse_args()

    npz = ROOT / "data" / "dataset" / f"hepatic_xpinn_{args.point}.npz"
    d = np.load(npz, allow_pickle=True)["data"].item()["domains"]
    ref = (float(np.asarray(d["sinusoid"]["p_gt"]).mean())
           - float(np.asarray(d["central"]["p_gt"]).mean())) * 10.0 * MM

    OUT.mkdir(parents=True, exist_ok=True)
    jf = OUT / f"interface_weight_{args.point}_seed{args.seed}.json"
    rows = json.loads(jf.read_text())["arms"] if jf.exists() else []

    for arm in args.arms:
        if any(r["arm"] == arm for r in rows):
            print(f"skip {arm}", flush=True); continue
        ns = _harness.load(str(npz))
        cfg = ns["cfg"]
        cfg.CHECKPOINT_DIR = str(OUT / "checkpoints" / f"iface_{arm}_{args.point}_s{args.seed}")
        if arm == "iface_p10":
            install_weighted_interface(ns, p_weight=10.0)
        elif arm == "lambda10":
            cfg.LAMBDA_INTERFACE = 100.0
        print(f"\n=== {arm}: LAMBDA_INTERFACE={cfg.LAMBDA_INTERFACE}, "
              f"p_weight={'10' if arm=='iface_p10' else '1'} ===", flush=True)

        torch.manual_seed(args.seed)
        nets, _ = ns["build_networks"]()
        log10_K = torch.tensor([0.0], requires_grad=True, device=ns["device"])
        t0 = time.time()
        ns["train_xpinn"](nets, log10_K, epochs=args.epochs, seed=args.seed,
                          log_every=args.probe_every)

        hv = exact_hvpg(ns, nets); k = 10.0 ** log10_K.item()
        rows.append(dict(arm=arm, point=args.point, seed=args.seed, epochs=args.epochs,
                         K_ratio_to_gt=k / ns["K_GT_CM2"], K_m2=k / cfg.M2_TO_CM2,
                         hvpg_mmhg=hv, hvpg_reference_mmhg=ref,
                         hvpg_abs_err_mmhg=abs(hv - ref),
                         hvpg_rel_err=abs(hv - ref) / abs(ref),
                         wall_time_s=time.time() - t0))
        jf.write_text(json.dumps({"arms": rows}, indent=2))
        print(f"    -> K={rows[-1]['K_ratio_to_gt']:.2f}x   "
              f"HVPG err={100*rows[-1]['hvpg_rel_err']:.2f}%   "
              f"(reference XPINN 5.00%, vanilla PINN 0.49%)", flush=True)


if __name__ == "__main__":
    main()
