# k and SCPG error against training step for the XPINN runs, up to 100k

import argparse, json
from pathlib import Path

from convergence_trace import CKPT, OUT, ROOT, reference, scpg  # puts src/ablation on sys.path
import _harness

EPOCHS = [1000, 2000, 5000] + list(range(10000, 100001, 5000))
RUNS = [(pt, sd) for pt in ("grad03", "grad06", "grad10", "grad12") for sd in range(4)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT / "convergence_xpinn_100k.json"))
    args = ap.parse_args()

    by_point, ref, rows = {}, {}, []
    for pt, sd in RUNS:
        d = CKPT / f"{pt}_seed{sd}"
        if not d.exists():
            print(f"  no checkpoints: {d.name}", flush=True); continue
        if pt not in by_point:
            by_point[pt] = _harness.load(str(ROOT / "data/dataset" / f"hepatic_xpinn_{pt}.npz"))
            ref[pt] = reference(pt)
        ns = by_point[pt]
        K_gt = ns["K_GT_M2"] * 1e4                      # cm^2
        for ep in EPOCHS:
            ck = d / f"xpinn_epoch{ep}.pt"
            if not ck.exists():
                continue
            nets, log10_K, _, _ = ns["load_checkpoint"](str(ck))
            K = float(10.0 ** log10_K.item())
            s = scpg(ns, nets)
            rows.append(dict(point=pt, seed=sd, epoch=ep, K_cm2=K, K_true_cm2=K_gt,
                             K_rel_err_pct=100 * abs(K / K_gt - 1),
                             scpg_mmhg=s, scpg_ref_mmhg=ref[pt],
                             scpg_rel_err_pct=100 * abs(s - ref[pt]) / abs(ref[pt])))
        print(f"  {pt} s{sd}: {sum(1 for r in rows if r['point'] == pt and r['seed'] == sd)} epochs",
              flush=True)

    Path(args.out).write_text(json.dumps({"runs": rows, "configuration": "XPINN lambda_int = 10",
                                          "schedule": "Adam-only; restarts at 25k and 50k"}, indent=2))
    print(f"\nwrote {len(rows)} points -> {Path(args.out).name}")


if __name__ == "__main__":
    main()
