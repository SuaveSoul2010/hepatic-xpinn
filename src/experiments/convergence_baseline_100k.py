# k and SCPG error against training step for the vanilla PINN runs, up to 100k

import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "baselines"))
import torch
import numpy as np
import common
from vanilla_pinn import SingleMLP

CKPT = ROOT / "src/baselines/results/checkpoints"
OUT = ROOT / "src/experiments/results"
STEPS = list(range(5000, 100001, 5000))
RUNS = [(p, s) for p in ("grad03", "grad06", "grad10", "grad12") for s in (0, 1, 2, 3)]


def main():
    dev = torch.device("cpu")
    cases, rows = {}, []
    for pt, sd in RUNS:
        d = CKPT / f"{pt}_seed{sd}"
        if not d.exists():
            print(f"  no checkpoints: {d.name}"); continue
        if pt not in cases:
            cases[pt] = common.load_case(ROOT / "data/dataset" / f"hepatic_xpinn_{pt}.npz")
        case = cases[pt]
        for st in STEPS:
            ck = d / f"vpinn_step{st}.pt"
            if not ck.exists():
                continue
            c = torch.load(ck, map_location="cpu")
            all_xy = np.concatenate(list(case.domain_xy.values()), axis=0)
            lo, hi = all_xy.min(axis=0), all_xy.max(axis=0)
            model = SingleMLP(lo, hi, int(c["width"]), int(c["layers"]),
                              case.u_ref, case.p_ref).to(dev)
            model.load_state_dict(c["model"]); model.eval()
            K = float(10.0 ** float(c["log_K"]))
            with torch.no_grad():
                hv = common.hvpg_from_model(lambda xy: model(xy), case, dev)
            K_gt = case.K_gt_cm2
            ref = case.hvpg_true_mmhg
            rows.append(dict(method="Vanilla PINN", point=pt, seed=sd, epoch=st,
                             K_cm2=K, K_true_cm2=K_gt,
                             K_rel_err_pct=100 * abs(K / K_gt - 1),
                             scpg_mmhg=hv, scpg_ref_mmhg=ref,
                             scpg_rel_err_pct=100 * abs(hv - ref) / abs(ref)))
        print(f"  {pt} s{sd}: {sum(1 for r in rows if r['point']==pt and r['seed']==sd)} steps",
              flush=True)

    (OUT / "convergence_baseline_100k.json").write_text(json.dumps({"runs": rows}, indent=2))
    print(f"\nwrote {len(rows)} points -> convergence_baseline_100k.json")


if __name__ == "__main__":
    main()
