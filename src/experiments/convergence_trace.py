# k and SCPG error against training step, from the saved XPINN checkpoints

import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ablation"))
import _harness
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CKPT = Path(__file__).resolve().parent / "results" / "checkpoints"
OUT = Path(__file__).resolve().parent / "results"
MMHG = 1.0 / 1333.22
EPOCHS = [1000, 2000, 5000] + list(range(10000, 50001, 5000))
RUNS = [("grad03", 0), ("grad03", 1), ("grad06", 0), ("grad06", 1),
        ("grad10", 0), ("grad10", 1), ("grad10", 2), ("grad10", 3),
        ("grad12", 0), ("grad12", 1), ("grad12", 2), ("grad12", 3)]


def scpg(ns, nets):
    m = {}
    for did in (3, 4):
        with torch.no_grad():
            m[did] = nets[did](ns["DOMAIN_SOURCES"][did].xyt)[2].mean().item()
    return (m[3] - m[4]) * MMHG


def reference(point):
    inner = np.load(ROOT / "data/dataset" / f"hepatic_xpinn_{point}.npz",
                    allow_pickle=True)["data"].item()["domains"]
    return (float(np.asarray(inner["sinusoid"]["p_gt"]).mean())
            - float(np.asarray(inner["central"]["p_gt"]).mean())) * 10.0 * MMHG


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT / "convergence_xpinn.json"))
    args = ap.parse_args()

    by_point, ref, rows = {}, {}, []
    for pt, sd in RUNS:
        d = CKPT / f"{pt}_seed{sd}"
        if not d.exists():
            print(f"  no checkpoints: {d.name}"); continue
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
        print(f"  {pt} s{sd}: {sum(1 for r in rows if r['point']==pt and r['seed']==sd)} epochs",
              flush=True)

    Path(args.out).write_text(json.dumps({"runs": rows}, indent=2))
    print(f"\nwrote {len(rows)} points -> {Path(args.out).name}")


if __name__ == "__main__":
    main()
