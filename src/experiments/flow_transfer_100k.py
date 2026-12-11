# Puts the recovered k back into the CFD at several inflow rates (100k runs)

import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "CFD" / "synthetic"))
import config, solve_flow

MMHG_PER_PA = 1.0 / 133.322
OUT = Path(__file__).resolve().parent / "results"
BL = ROOT / "src" / "baselines" / "results"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--multipliers", nargs="+", type=float, default=[0.5, 1.0, 1.5, 2.0])
    ap.add_argument("--out", default=str(OUT / "flow_transfer_100k.json"))
    args = ap.parse_args()

    xp = [r for f in sorted(OUT.glob("sweep_extended_100k_grad*_s*.json"))
          for r in json.loads(f.read_text())["runs"]]
    bl = [r for f in sorted(BL.glob("fair_baselines_100k_grad*_s*.json"))
          for r in json.loads(f.read_text())["runs"] if r["method"] == "vanilla_pinn"]
    methods = {"XPINN": [(r["point"], r["seed"], r["K_m2"], r["K_gt_m2"]) for r in xp],
               "Vanilla PINN": [(r["dataset"], r["seed"], r["K_pred_m2"], r["K_true_m2"]) for r in bl]}
    print(f"{len(xp)} XPINN runs, {len(bl)} single-network runs", flush=True)

    cache = {}
    def scpg(K, q):
        key = (f"{K:.10e}", f"{q:.10e}")
        if key not in cache:
            cache[key] = solve_flow.solve(K, q_total=q, verbose=False)[0]["sinusoidal_bed_pa"] * MMHG_PER_PA
        return cache[key]

    Q0 = config.Q_TOTAL
    rows, t0 = [], time.time()
    for meth, runs in methods.items():
        for pt, sd, Kp, Kt in runs:
            for mult in args.multipliers:
                q = Q0 * mult
                truth, pred = scpg(Kt, q), scpg(Kp, q)
                rows.append(dict(method=meth, point=pt, seed=sd, flow_multiplier=mult,
                                 K_pred_m2=Kp, K_true_m2=Kt, K_rel_err=abs(Kp - Kt) / Kt,
                                 scpg_true_mmhg=truth, scpg_pred_mmhg=pred,
                                 scpg_abs_err=abs(pred - truth),
                                 scpg_rel_err=abs(pred - truth) / abs(truth)))
            print(f"  {meth:14s}{pt} s{sd}  K err {100*abs(Kp-Kt)/Kt:5.1f}%  done", flush=True)

    Path(args.out).write_text(json.dumps({"runs": rows, "Q_base_m2_per_s": Q0,
                                          "budget": "100k epochs, matched"}, indent=2))
    print(f"\n{len(rows)} predictions, {len(cache)} CFD solves, {time.time()-t0:.0f}s\n")


if __name__ == "__main__":
    main()
