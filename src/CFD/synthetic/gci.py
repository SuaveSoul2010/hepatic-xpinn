from __future__ import annotations

import math

SAFETY_FACTOR = 1.25  # Roache Fs for three-level studies
NOISE_FLOOR = 1e-6


def richardson(values, ratio, safety=SAFETY_FACTOR, noise_floor=NOISE_FLOOR):
    f3, f2, f1 = (float(value) for value in values)
    eps21, eps32 = f2 - f1, f3 - f2
    scale = max(abs(f1), 1e-30)
    result = {
        "coarse": f3, "medium": f2, "fine": f1,
        "relative_change_medium_to_fine": abs(eps21) / scale,
        "relative_change_coarse_to_medium": abs(eps32) / scale,
    }
    if abs(eps21) <= noise_floor * scale and abs(eps32) <= noise_floor * scale:
        result["status"] = "converged_below_noise_floor"
        result["noise_floor"] = noise_floor
        return result
    if abs(eps21) <= 1e-13 * scale or abs(eps32) <= 1e-13 * scale:
        result["status"] = "insensitive_or_roundoff_limited"
        return result
    convergence_ratio = eps32 / eps21
    if convergence_ratio <= 0.0:
        # sign flip means the levels bracket the value
        result["status"] = "oscillatory"
        result["convergence_ratio"] = convergence_ratio
        return result
    order = math.log(convergence_ratio) / math.log(ratio)
    denominator = ratio ** order - 1.0
    if abs(denominator) < 1e-12:
        result["status"] = "degenerate_order"
        result["observed_order"] = order
        return result
    result.update({
        "status": "ok" if 0.5 <= order <= 5.0 else "outside_asymptotic_range",
        "convergence_ratio": convergence_ratio,
        "observed_order": order,
        "richardson_extrapolated": f1 + eps21 / denominator,
        "gci_fine_percent": 100.0 * safety * abs(eps21 / scale) / abs(denominator),
        "gci_medium_percent": 100.0 * safety * abs(eps32 / max(abs(f2), 1e-30)) / abs(denominator),
    })
    return result
