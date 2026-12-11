from __future__ import annotations

import argparse
import json
from pathlib import Path

import config
import solve_flow

QOIS = ("portal_to_central_pa", "artery_to_central_pa", "sinusoidal_bed_pa",
        "mean_speed_sinusoid_um_per_s", "rms_speed_central_um_per_s",
        "continuity_residual_per_s")


def sweep(name, values, solve_kwargs, baseline_value, permeability):
    rows = []
    for value in values:
        kwargs = dict(solve_kwargs)
        kwargs[name] = value
        k = kwargs.pop("permeability", permeability)
        result, _ = solve_flow.solve(k, verbose=False, **kwargs)
        rows.append({"value": value, **{q: result[q] for q in QOIS}})
        print(f"    {name}={value:<12.6g} " +
              "  ".join(f"{q.split('_')[0]}={result[q]:.6g}" for q in QOIS[:3]))
    reference = min(rows, key=lambda r: abs(r["value"] - baseline_value))
    for row in rows:
        row["relative_change_vs_baseline"] = {
            q: abs(row[q] - reference[q]) / max(abs(reference[q]), 1e-30) for q in QOIS}
    return {"parameter": name, "baseline": baseline_value, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=float, required=True,
                        help="Calibrated permeability at the operating point")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    report = {"provenance": config.provenance(), "operating_point": {
        "permeability_m2": args.k, "q_total_m2_per_s": config.Q_TOTAL,
        "portal_flow_fraction": config.PORTAL_FLOW_FRACTION,
        "grad_div_gamma": config.GRAD_DIV_GAMMA}, "sweeps": []}

    print("grad-div stabilisation, which should be insensitive:")
    report["sweeps"].append(sweep(
        "gamma", [0.0, 1.0, 10.0, config.GRAD_DIV_GAMMA, 1000.0],
        {}, config.GRAD_DIV_GAMMA, args.k))

    print("\npermeability (physical):")
    report["sweeps"].append(sweep(
        "permeability", [args.k * f for f in (0.5, 0.8, 1.0, 1.25, 2.0)],
        {}, args.k, args.k))

    print("\ntotal flow (physical):")
    report["sweeps"].append(sweep(
        "q_total", [config.Q_TOTAL * f for f in (0.5, 0.8, 1.0, 1.25, 2.0)],
        {}, config.Q_TOTAL, args.k))

    print("\nportal flow fraction (physical):")
    report["sweeps"].append(sweep(
        "portal_fraction", [0.60, 0.70, 0.75, 0.80, 0.90],
        {}, config.PORTAL_FLOW_FRACTION, args.k))

    print("\n=== sensitivity summary: max relative change across each sweep ===")
    print(f"  {'parameter':18s} " + "  ".join(f"{q.split('_')[0][:9]:>10s}" for q in QOIS))
    for entry in report["sweeps"]:
        worst = {q: max(r["relative_change_vs_baseline"][q] for r in entry["rows"])
                 for q in QOIS}
        print(f"  {entry['parameter']:18s} " +
              "  ".join(f"{worst[q]:10.2e}" for q in QOIS))

    gamma_entry = report["sweeps"][0]
    gamma_worst = max(r["relative_change_vs_baseline"]["portal_to_central_pa"]
                      for r in gamma_entry["rows"])
    verdict = "insensitive" if gamma_worst < 1e-3 else "SENSITIVE, stabilisation is altering the solution"
    print(f"\n  grad-div gamma: portal-central varies by {gamma_worst:.2e} -> {verdict}")
    report["gamma_verdict"] = verdict
    report["gamma_max_relative_change"] = gamma_worst

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nJSON written to: {args.json}")


if __name__ == "__main__":
    main()
