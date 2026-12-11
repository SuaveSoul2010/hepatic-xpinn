from __future__ import annotations

import argparse, json, time
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]

import functools
import common as C
import vanilla_pinn, blackbox_mlp

METHODS = {"vanilla_pinn": vanilla_pinn.run, "blackbox_mlp": blackbox_mlp.run,
           "vanilla_pinn_indicator": functools.partial(vanilla_pinn.run, domain_indicator=True),
           # lambda_int = 100
           "vanilla_pinn_indicator_iface": functools.partial(vanilla_pinn.run, domain_indicator=True,
                                                             interface_weight=100.0),
           # lambda_int = 10, as in the 100k runs
           "vanilla_pinn_indicator_iface10": functools.partial(vanilla_pinn.run, domain_indicator=True,
                                                               interface_weight=10.0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--points", nargs="+", default=["grad03", "grad06", "grad10", "grad12"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--methods", nargs="+", default=["vanilla_pinn", "blackbox_mlp"],
                    choices=list(METHODS))
    ap.add_argument("--epochs", type=int, default=25000)
    ap.add_argument("--use-source", action="store_true",
                    help="enforce div(u)=s instead of div(u)=0 (XPINN uses 0)")
    ap.add_argument("--out", default=None, help="results filename (default: fair_baselines_<N>k.json)")
    ap.add_argument("--resume", type=int, default=None, metavar="STEP",
                    help="resume vanilla_pinn runs from this checkpoint step")
    args = ap.parse_args()

    out = HERE / "results"; out.mkdir(exist_ok=True)
    # one results file per budget, since finished runs are keyed only by method, point and seed
    jf = out / (args.out or f"fair_baselines_{args.epochs//1000}k.json")
    runs = json.loads(jf.read_text())["runs"] if jf.exists() else []
    done = {(r["method"], r["dataset"], r["seed"]) for r in runs}

    for pt in args.points:
        case = C.load_case(ROOT / "data" / "dataset" / f"hepatic_xpinn_{pt}.npz")
        for method in args.methods:
            for seed in args.seeds:
                if (method, pt, seed) in done:
                    print(f"skip {method} {pt} s{seed}", flush=True); continue
                print(f"\n=== {method}  {pt}  seed {seed} ===", flush=True)
                t0 = time.time()
                kw = dict(seed=seed, epochs=args.epochs)
                if method.startswith("vanilla_pinn"):
                    tag = (f"{pt}_seed{seed}" if method == "vanilla_pinn"
                           else f"{method.removeprefix('vanilla_pinn_')}_{pt}_seed{seed}")
                    kw["use_source"] = args.use_source
                    kw["checkpoint_dir"] = str(out / "checkpoints" / tag)
                    if args.resume:
                        ck = out / "checkpoints" / tag / f"vpinn_step{args.resume}.pt"
                        if ck.exists():
                            kw["resume_from"] = str(ck)
                r = METHODS[method](case, **kw)
                r["method"] = method   # run() gives both interface variants the same name
                r["wall_time_s"] = time.time() - t0
                runs.append(r)
                jf.write_text(json.dumps({"runs": runs}, indent=2))
                k = "n/a" if r["K_ratio_to_gt"] is None else f"{r['K_ratio_to_gt']:.2f}x"
                print(f"    -> K={k}  HVPG={r['hvpg_pred_mmhg']:.3f} "
                      f"(true {r['hvpg_true_mmhg']:.3f}, err {r['hvpg_abs_err_mmhg']:.3f})",
                      flush=True)

    print(f"\n{'method':14s}{'dataset':9s}{'seed':>5s}{'K/Kgt':>9s}"
          f"{'HVPG err':>10s}{'rel%':>8s}{'time':>8s}")
    for r in runs:
        k = "  n/a" if r["K_ratio_to_gt"] is None else f"{r['K_ratio_to_gt']:8.2f}"
        print(f"{r['method']:14s}{r['dataset']:9s}{r['seed']:5d}{k}"
              f"{r['hvpg_abs_err_mmhg']:10.3f}{100*r['hvpg_rel_err']:7.2f}%"
              f"{r['wall_time_s']/60:7.1f}m")


if __name__ == "__main__":
    main()
