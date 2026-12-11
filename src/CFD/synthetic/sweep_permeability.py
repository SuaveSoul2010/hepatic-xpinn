from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import config
import figure_io
import figstyle
import solve_flow as solver

CSPH_MMHG = 10.0      # clinically significant portal hypertension
VARICEAL_MMHG = 12.0  # variceal bleeding risk


def crossing(rows, threshold):
    ordered = sorted(rows, key=lambda r: r["permeability_m2"])
    for lower, upper in zip(ordered, ordered[1:]):
        a, b = upper["portal_to_central_mmhg"], lower["portal_to_central_mmhg"]
        if (a - threshold) * (b - threshold) <= 0 and a != b:
            weight = (threshold - a) / (b - a)
            return math.exp(math.log(upper["permeability_m2"]) + weight * (
                math.log(lower["permeability_m2"]) - math.log(upper["permeability_m2"])))
    return None


def plot_sweep(rows, thresholds, k_healthy, figure_path, dpi=160):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figstyle.use_style()
    figure, axis = figstyle.figure("column", 0.92)
    k = [r["permeability_m2"] for r in rows]
    g = [r["portal_to_central_mmhg"] for r in rows]
    axis.plot(k, g, "o-", color="#2C6FBB", lw=1.6, ms=4.5, label="model")
    axis.axhspan(1, 5, color="#1E8A5F", alpha=0.10, label="normal (1-5 mmHg)")
    for value, style, label in ((CSPH_MMHG, "--", "CSPH (10 mmHg)"),
                                (VARICEAL_MMHG, ":", "variceal risk (12 mmHg)")):
        axis.axhline(value, color="#C0392B", ls=style, lw=1.2, label=label)
        crossed = thresholds["csph_10mmhg" if value == CSPH_MMHG else "variceal_12mmhg"]
        if crossed:
            axis.plot([crossed], [value], "*", color="#C0392B", ms=13)
    axis.axvline(k_healthy, color="#8A94A6", lw=1.0)
    axis.annotate("calibrated\nhealthy", xy=(k_healthy, 3.0), xytext=(k_healthy * 0.92, 6),
                  fontsize=figstyle.ANNOTATION_PT, color=figstyle.GUIDE, ha="right")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("sinusoidal permeability K (m$^2$)")
    axis.set_ylabel("portal-central gradient (mmHg)")
    axis.set_title("Sinusoidal resistance and portal pressure")
    axis.grid(alpha=0.25, which="both")
    axis.legend(loc="lower left")
    for written in figure_io.save(figure, figure_path, dpi=dpi):
        print(f"Figure written to: {written}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=float, required=True,
                        help="Calibrated healthy permeability (m^2)")
    parser.add_argument("--factor-min", type=float, default=0.08,
                        help="Lowest K as a fraction of the healthy value")
    parser.add_argument("--factor-max", type=float, default=1.5)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--figure", type=Path,
                        default=config.K_SWEEP_FIGURE)
    args = parser.parse_args()

    factors = np.geomspace(args.factor_max, args.factor_min, args.steps)
    print(f"Healthy K = {args.k:.4e} m^2, sweeping {args.factor_max:.2f}x down to "
          f"{args.factor_min:.2f}x over {args.steps} points\n")
    print(f"  {'K/K_healthy':>12s} {'K (m^2)':>12s} {'gradient':>12s} "
          f"{'sinusoid u':>12s} {'peak u':>10s}")
    rows = []
    for factor in factors:
        permeability = args.k * float(factor)
        result, _ = solver.solve(permeability, verbose=False)
        row = {"factor": float(factor), "permeability_m2": permeability,
               "portal_to_central_mmhg": result["portal_to_central_mmhg"],
               "portal_to_central_pa": result["portal_to_central_pa"],
               "sinusoidal_bed_pa": result["sinusoidal_bed_pa"],
               "mean_speed_sinusoid_um_per_s": result["mean_speed_sinusoid_um_per_s"],
               "peak_speed_um_per_s": result["peak_speed_um_per_s"],
               "continuity_residual_per_s": result["continuity_residual_per_s"]}
        rows.append(row)
        print(f"  {factor:12.4f} {permeability:12.4e} "
              f"{row['portal_to_central_mmhg']:9.3f} mmHg "
              f"{row['mean_speed_sinusoid_um_per_s']:9.1f} um/s "
              f"{row['peak_speed_um_per_s']:9.1f}")

    thresholds = {name: crossing(rows, value)
                  for name, value in (("csph_10mmhg", CSPH_MMHG),
                                      ("variceal_12mmhg", VARICEAL_MMHG))}
    print("\nThreshold crossings:")
    for name, value in thresholds.items():
        if value is None:
            print(f"  {name:18s} not reached in the swept range")
        else:
            print(f"  {name:18s} K = {value:.4e} m^2  "
                  f"({args.k / value:.2f}x reduction from healthy)")

    speeds = [r["mean_speed_sinusoid_um_per_s"] for r in rows]
    print(f"\n  sinusoid speed across the whole sweep: "
          f"{min(speeds):.1f} to {max(speeds):.1f} um/s "
          f"(spread {(max(speeds) - min(speeds)) / np.mean(speeds):.2e} relative)")
    print("  Velocity is set by continuity and the geometry and never by K, so the sweep "
          "moves pressure alone.")

    report = {"provenance": config.provenance(),
              "healthy_permeability_m2": args.k, "rows": rows,
              "thresholds_m2": thresholds,
              "csph_mmhg": CSPH_MMHG, "variceal_mmhg": VARICEAL_MMHG}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nJSON written to: {args.json}")

    plot_sweep(rows, thresholds, args.k, args.figure)


if __name__ == "__main__":
    main()
