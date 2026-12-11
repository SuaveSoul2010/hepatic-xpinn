# Retrains the XPINN with Gaussian noise added to the observations

import argparse, json, math, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ablation"))
import _harness
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
MM = 1.0 / 1333.22


def add_noise(ns, npz, mult, seed):
    raw = np.load(npz, allow_pickle=True)
    so = raw["data"].item()["sparse_observations"]
    u_sd = float(np.asarray(so["u_noise_std"])) * mult     # m/s
    p_sd = float(np.asarray(so["p_noise_std"])) * mult     # Pa
    cfg, PointCloud = ns["cfg"], ns["PointCloud"]
    rng = np.random.default_rng(1000 + seed)

    new = []
    for name, dom, pc in ns["SPARSE_DATA_SOURCES"]:
        uvp = pc.uvp.detach().cpu().numpy().copy()
        mu, mv, mp = pc.component_mask
        # uvp is CGS: velocity cm/s, pressure dyn/cm^2
        if mu: uvp[:, 0] += rng.normal(0, u_sd * cfg.M_TO_CM, len(uvp))
        if mv: uvp[:, 1] += rng.normal(0, u_sd * cfg.M_TO_CM, len(uvp))
        if mp: uvp[:, 2] += rng.normal(0, p_sd * cfg.PA_TO_DYN_CM2, len(uvp))
        new.append((name, dom, PointCloud(pc.xyt.detach().cpu().numpy(), uvp=uvp,
                                          component_mask=pc.component_mask)))
    ns["SPARSE_DATA_SOURCES"] = new
    return u_sd, p_sd


def exact_hvpg(ns, nets):
    m = {}
    for did in (3, 4):
        with torch.no_grad():
            m[did] = nets[did](ns["DOMAIN_SOURCES"][did].xyt)[2].mean().item()
    return (m[3] - m[4]) * MM


def reference(npz):
    d = np.load(npz, allow_pickle=True)["data"].item()["domains"]
    return (float(np.asarray(d["sinusoid"]["p_gt"]).mean())
            - float(np.asarray(d["central"]["p_gt"]).mean())) * 10.0 * MM


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--point", default="grad10")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--multipliers", nargs="+", type=float, default=[1.0, 2.0])
    ap.add_argument("--epochs", type=int, default=50000)
    ap.add_argument("--probe-every", type=int, default=10000)
    args = ap.parse_args()

    npz = ROOT / "data" / "dataset" / f"hepatic_xpinn_{args.point}.npz"
    ref = reference(npz)
    OUT.mkdir(parents=True, exist_ok=True)
    jf = OUT / f"noise_robustness_{args.point}.json"
    rows = json.loads(jf.read_text())["runs"] if jf.exists() else []

    for mult in args.multipliers:
        for seed in args.seeds:
            if any(r["noise_multiplier"] == mult and r["seed"] == seed for r in rows):
                print(f"skip noise {mult}x seed {seed}", flush=True); continue
            ns = _harness.load(str(npz))
            ns["cfg"].CHECKPOINT_DIR = str(OUT / "checkpoints" / f"noise{mult}_{args.point}_s{seed}")
            u_sd, p_sd = add_noise(ns, npz, mult, seed)
            print(f"\n=== noise {mult}x  ({args.point} s{seed})  "
                  f"sigma_u={u_sd*1e6:.2f} um/s  sigma_p={p_sd:.3f} Pa ===", flush=True)

            torch.manual_seed(seed)
            nets, _ = ns["build_networks"]()
            log10_K = torch.tensor([0.0], requires_grad=True, device=ns["device"])
            t0 = time.time()
            ns["train_xpinn"](nets, log10_K, epochs=args.epochs, seed=seed,
                              log_every=args.probe_every)
            hv = exact_hvpg(ns, nets); k = 10.0 ** log10_K.item()
            rows.append(dict(point=args.point, seed=seed, noise_multiplier=mult,
                             sigma_u_m_per_s=u_sd, sigma_p_pa=p_sd, epochs=args.epochs,
                             K_ratio_to_gt=k / ns["K_GT_CM2"], K_m2=k / ns["cfg"].M2_TO_CM2,
                             K_rel_err=abs(k / ns["K_GT_CM2"] - 1),
                             hvpg_mmhg=hv, hvpg_reference_mmhg=ref,
                             hvpg_rel_err=abs(hv - ref) / abs(ref),
                             wall_time_s=time.time() - t0))
            jf.write_text(json.dumps({"runs": rows}, indent=2))
            print(f"    -> K={rows[-1]['K_ratio_to_gt']:.2f}x ({100*rows[-1]['K_rel_err']:.1f}%)   "
                  f"SCPG={100*rows[-1]['hvpg_rel_err']:.2f}%   "
                  f"(noise-free: K 41%, SCPG 5.00%)", flush=True)


if __name__ == "__main__":
    main()
