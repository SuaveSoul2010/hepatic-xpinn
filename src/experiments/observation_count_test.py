# Retrains the XPINN on fewer or more observations than the default 90

import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ablation"))
import _harness
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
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
    ap.add_argument("--point", default="grad10")
    ap.add_argument("--seed", type=int, default=0)
    # (points per inlet, outlet points), default (20, 50)
    ap.add_argument("--counts", nargs="+", default=["5,10", "10,25", "40,100"],
                    help="comma-separated inlet,outlet pairs")
    ap.add_argument("--epochs", type=int, default=50000)
    ap.add_argument("--probe-every", type=int, default=10000)
    args = ap.parse_args()

    npz = ROOT / "data" / "dataset" / f"hepatic_xpinn_{args.point}.npz"
    ref = reference(npz)
    OUT.mkdir(parents=True, exist_ok=True)
    jf = OUT / f"observation_count_{args.point}.json"
    rows = json.loads(jf.read_text())["runs"] if jf.exists() else []

    for spec in args.counts:
        n_in, n_out = (int(x) for x in spec.split(","))
        total = 2 * n_in + n_out
        if any(r["n_inlet"] == n_in and r["n_outlet"] == n_out and r.get("seed", 0) == args.seed
               for r in rows):
            print(f"skip {n_in},{n_out}", flush=True); continue
        patches = [(f"self.N_SPARSE_INLET = 20", f"self.N_SPARSE_INLET = {n_in}"),
                   (f"self.N_SPARSE_OUTLET = 50", f"self.N_SPARSE_OUTLET = {n_out}")]
        ns = _harness.load(str(npz), patches=patches)
        ns["cfg"].CHECKPOINT_DIR = str(OUT / "checkpoints" / (f"obs{n_in}_{n_out}_{args.point}" + (f"_s{args.seed}" if args.seed else "")))
        got = sum(s.xyt.shape[0] for _, _, s in ns["SPARSE_DATA_SOURCES"])
        assert got == total, f"expected {total} points, got {got}"
        print(f"\n=== {n_in} per inlet + {n_out} outlet = {total} labelled points ===", flush=True)

        torch.manual_seed(args.seed)
        nets, _ = ns["build_networks"]()
        log10_K = torch.tensor([0.0], requires_grad=True, device=ns["device"])
        t0 = time.time()
        ns["train_xpinn"](nets, log10_K, epochs=args.epochs, seed=args.seed,
                          log_every=args.probe_every)
        hv = exact_hvpg(ns, nets); k = 10.0 ** log10_K.item()
        rows.append(dict(point=args.point, seed=args.seed, n_inlet=n_in, n_outlet=n_out,
                         n_total=total, epochs=args.epochs,
                         K_ratio_to_gt=k / ns["K_GT_CM2"], K_rel_err=abs(k / ns["K_GT_CM2"] - 1),
                         hvpg_mmhg=hv, hvpg_reference_mmhg=ref,
                         hvpg_rel_err=abs(hv - ref) / abs(ref), wall_time_s=time.time() - t0))
        jf.write_text(json.dumps({"runs": rows}, indent=2))
        print(f"    -> {total} pts: K={rows[-1]['K_ratio_to_gt']:.2f}x "
              f"({100*rows[-1]['K_rel_err']:.1f}%)   SCPG={100*rows[-1]['hvpg_rel_err']:.2f}%   "
              f"(90 pts: K 41%, SCPG 5.00%)", flush=True)


if __name__ == "__main__":
    main()
