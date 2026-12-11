# figures/results/convergence: k and SCPG error against training step, 0 to 100k

import json, statistics as st, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "CFD" / "synthetic"))
import figstyle, figure_io

RES = ROOT / "src/experiments/results"
BASE = ROOT / "src/baselines/results"
FIG = ROOT / "figures" / "results"


def band(ax, runs, key, color, marker, label):
    eps = sorted({r["epoch"] for r in runs})
    vals = [[r[key] for r in runs if r["epoch"] == e] for e in eps]
    mu = [st.mean(v) for v in vals]
    # shade min to max, since mean +/- sd can go negative on a log axis
    ax.fill_between(eps, [min(v) for v in vals], [max(v) for v in vals],
                    color=color, alpha=0.15, lw=0)
    ax.plot(eps, mu, marker=marker, color=color, label=label, ms=3)


def mlp_scpg():
    def runs(p):
        r = json.loads(p.read_text())
        return r["runs"] if isinstance(r, dict) else r
    r50 = [x for p in [BASE / "fair_baselines_50k.json", *sorted(BASE.glob("fair_baselines_50k_extra_*.json"))]
           for x in runs(p) if x["method"] == "blackbox_mlp"]
    r100 = runs(BASE / "fair_baselines_100k_mlp.json")
    return {50000: [100 * x["hvpg_rel_err"] for x in r50], 100000: [100 * x["hvpg_rel_err"] for x in r100]}


def main():
    x = json.loads((RES / "convergence_xpinn_100k.json").read_text())["runs"]
    v = json.loads((RES / "convergence_baseline_100k.json").read_text())["runs"]
    m = mlp_scpg()
    assert len(x) == 16 * 22 and len(v) == 16 * 20 and all(len(s) == 16 for s in m.values())
    C = figstyle.SERIES

    figstyle.use_style()
    fig, (a1, a2) = figstyle.figure("text", 0.38, ncols=2)

    band(a1, x, "K_rel_err_pct", C[0], "o", "XPINN")
    band(a1, v, "K_rel_err_pct", C[1], "s", "Vanilla PINN")
    a1.set_ylabel("$k$ relative error (%)")
    a1.set_title("permeability recovery")

    band(a2, x, "scpg_rel_err_pct", C[0], "o", "XPINN")
    band(a2, v, "scpg_rel_err_pct", C[1], "s", "Vanilla PINN")
    for e, s in m.items():
        mu = st.mean(s)
        a2.errorbar([e], [mu], yerr=[[mu - min(s)], [max(s) - mu]], fmt="D", ms=3.5,
                    color=C[2], capsize=2, lw=0.8, label="Black-box MLP" if e == 50000 else None)
    a2.set_ylabel("SCPG relative error (%)")
    a2.set_title("pressure-gradient reconstruction")

    for a in (a1, a2):
        a.set_yscale("log"); a.set_xlabel("training epoch")
        a.set_xlim(0, 102000)
        a.set_xticks(range(0, 100001, 20000))
        a.set_xticklabels(["0", "20k", "40k", "60k", "80k", "100k"])
        for e in (25000, 50000):   # where the XPINN restarts Adam
            a.axvline(e, color=figstyle.GUIDE, lw=0.8, ls=(0, (4, 3)), zorder=0)
    h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    fig.legend(h1 + h2[2:], l1 + l2[2:], loc="outside lower center", ncol=3, frameon=False)

    for w in figure_io.save(fig, FIG / "convergence"):
        print("  written:", w.relative_to(ROOT))


if __name__ == "__main__":
    main()
