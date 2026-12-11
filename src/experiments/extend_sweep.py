# Continues the XPINN sweep from its checkpoints, e.g. 25k to 50k or 50k to 100k epochs

import argparse, json, math, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ablation"))
import _harness
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
CK = OUT / "checkpoints"
MM = 1.0 / 1333.22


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
    ap.add_argument("--from-epoch", type=int, default=25000)
    ap.add_argument("--to-epoch", type=int, default=50000)
    ap.add_argument("--probe-every", type=int, default=5000)
    ap.add_argument("--out", default="sweep_extended.json",
                    help="results file in results/ (a new file for a further extension)")
    ap.add_argument("--points", nargs="+", default=None, help="only these cases")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="only these seeds")
    args = ap.parse_args()

    sweep = json.loads((OUT / "sweep_datasets.json").read_text())["runs"]
    jf = OUT / args.out
    done = json.loads(jf.read_text())["runs"] if jf.exists() else []
    seen = {(r["point"], r["seed"]) for r in done}
    cache = {}

    for r in sorted(sweep, key=lambda x: (x["point"], x["seed"])):
        pt, sd = r["point"], r["seed"]
        if (args.points and pt not in args.points) or (args.seeds is not None and sd not in args.seeds):
            continue
        if (pt, sd) in seen:
            print(f"skip {pt} s{sd}", flush=True); continue
        ck = CK / f"{pt}_seed{sd}" / f"xpinn_epoch{args.from_epoch}.pt"
        if not ck.exists():
            print(f"missing {ck}", flush=True); continue
        npz = ROOT / "data" / "dataset" / f"hepatic_xpinn_{pt}.npz"
        if pt not in cache:
            cache[pt] = _harness.load(str(npz))
        ns = cache[pt]
        ns["cfg"].CHECKPOINT_DIR = str(CK / f"{pt}_seed{sd}")

        print(f"\n=== {pt} seed {sd}: {args.from_epoch} -> {args.to_epoch} ===", flush=True)
        nets, log10_K, _, _ = ns["load_checkpoint"](str(ck))
        t0 = time.time()
        ns["train_xpinn"](nets, log10_K, epochs=args.to_epoch - args.from_epoch,
                          seed=sd, log_every=args.probe_every,
                          start_epoch=args.from_epoch)

        ref = reference(npz); hv = exact_hvpg(ns, nets)
        k_cm2 = 10.0 ** log10_K.item()
        row = dict(point=pt, seed=sd, epochs=args.to_epoch,
                   K_m2=k_cm2 / ns["cfg"].M2_TO_CM2, K_gt_m2=ns["K_GT_M2"],
                   K_ratio_to_gt=k_cm2 / ns["K_GT_CM2"],
                   hvpg_mmhg=hv, hvpg_reference_mmhg=ref,
                   hvpg_abs_err_mmhg=abs(hv - ref), hvpg_rel_err=abs(hv - ref) / abs(ref),
                   K_ratio_at_25k=r["after_adam"]["K_ratio_to_gt"], from_epoch=args.from_epoch,
                   wall_time_s=time.time() - t0)
        done.append(row)
        jf.write_text(json.dumps({"runs": done}, indent=2))
        print(f"    -> K {row['K_ratio_at_25k']:.2f}x -> {row['K_ratio_to_gt']:.2f}x   "
              f"HVPG {100*row['hvpg_rel_err']:.2f}%", flush=True)


if __name__ == "__main__":
    main()
