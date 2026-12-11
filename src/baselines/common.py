# Data loading and scoring shared by the baselines

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import torch

UM_TO_CM = 1.0e-4
M_TO_CM = 100.0
PA_TO_DYN_CM2 = 10.0
M2_TO_CM2 = 1.0e4
MMHG_TO_DYN_CM2 = 1333.22

RHO = 1.06      # g/cm^3
MU = 0.035      # Poise

# same seeds as the XPINN, so every method gets the same points
SEED_ARTERY_INLET, SEED_PORTAL_INLET, SEED_OUTLET = 0, 1, 3
N_INLET, N_OUTLET, N_GAUGE = 20, 50, 400

K_LOG10_LO, K_LOG10_HI = -14.0, -6.0    # soft prior on log10(K / cm^2)
K_INIT_CM2 = 1.0                        # same starting point as the XPINN

DOMAIN_IDS = {"artery": 1, "portal": 2, "sinusoid": 3, "central": 4}


@dataclass
class Case:
    name: str
    K_gt_cm2: float
    K_gt_m2: float
    u_ref: float
    p_ref: float
    l_ref: float = 400.0 * UM_TO_CM
    domain_xy: dict = field(default_factory=dict)      # id -> (N,2) cm
    domain_source: dict = field(default_factory=dict)  # id -> (N,1) 1/s
    obs: list = field(default_factory=list)            # (name, xy, uvp, mask)
    interfaces: list = field(default_factory=list)     # (name, id_a, id_b, xy cm)
    gauge_xy: np.ndarray = None
    hvpg_true_mmhg: float = 0.0

    @property
    def mass_scale(self):
        return self.u_ref / self.l_ref

    @property
    def momentum_scale(self):
        return self.p_ref / self.l_ref


def _to_cm(xy_um):
    return np.asarray(xy_um, dtype=np.float64) * UM_TO_CM


def _uvp_cgs(u_ms, p_pa):
    u = np.asarray(u_ms, dtype=np.float64) * M_TO_CM
    p = np.asarray(p_pa, dtype=np.float64).reshape(-1, 1) * PA_TO_DYN_CM2
    return np.concatenate([u, p], axis=1)


def _subsample(block, n, seed):
    idx = np.random.default_rng(seed).choice(len(block["xy"]), size=n, replace=False)
    return _to_cm(block["xy"][idx]), _uvp_cgs(block["u_gt"][idx], block["p_gt"][idx])


def load_case(npz_path) -> Case:
    raw = np.load(npz_path, allow_pickle=True)
    inner = raw["data"].item()
    diag = json.loads(str(raw["metadata_json"]))["diagnostics"]

    K_gt_m2 = float(np.asarray(raw["K_gt"]).squeeze())
    case = Case(
        name=str(npz_path).split("hepatic_xpinn_")[-1].replace(".npz", ""),
        K_gt_m2=K_gt_m2, K_gt_cm2=K_gt_m2 * M2_TO_CM2,
        u_ref=diag["peak_speed_um_per_s"] * UM_TO_CM,
        p_ref=diag["portal_to_central_pa"] * PA_TO_DYN_CM2,
    )

    for name, did in DOMAIN_IDS.items():
        d = inner["domains"][name]
        case.domain_xy[did] = _to_cm(d["xy"])
        case.domain_source[did] = np.asarray(d["source_per_s"], dtype=np.float64).reshape(-1, 1)

    # masks for which components each source measures (Doppler gives no pressure)
    a_xy, a_uvp = _subsample(inner["interfaces"]["artery_trunk"], N_INLET, SEED_ARTERY_INLET)
    p_xy, p_uvp = _subsample(inner["interfaces"]["portal_trunk"], N_INLET, SEED_PORTAL_INLET)
    o_xy, o_uvp = _subsample(inner["domains"]["central"], N_OUTLET, SEED_OUTLET)
    # only the VPINN variant with an interface penalty uses these
    case.interfaces = [(nm, a, b, _to_cm(inner["interfaces"][nm]["xy"]))
                       for nm, a, b in (("artery_sinusoid", 1, 3), ("portal_sinusoid", 2, 3),
                                        ("sinusoid_central", 3, 4))]

    case.obs = [("inlet_1", a_xy, a_uvp, (True, True, True)),
                ("inlet_2", p_xy, p_uvp, (True, True, True)),
                ("outlet_1", o_xy, o_uvp, (True, True, False))]

    gidx = np.random.default_rng(7).choice(len(inner["domains"]["central"]["xy"]),
                                           size=N_GAUGE, replace=False)
    case.gauge_xy = _to_cm(inner["domains"]["central"]["xy"][gidx])

    # SCPG: mean sinusoid pressure minus mean central-vein pressure
    p_sin = float(np.asarray(inner["domains"]["sinusoid"]["p_gt"]).mean())
    p_cv = float(np.asarray(inner["domains"]["central"]["p_gt"]).mean())
    case.hvpg_true_mmhg = (p_sin - p_cv) * PA_TO_DYN_CM2 / MMHG_TO_DYN_CM2
    return case


def hvpg_from_model(predict, case, device):
    out = {}
    for did in (3, 4):
        t = torch.tensor(case.domain_xy[did], dtype=torch.float32, device=device)
        with torch.no_grad():
            out[did] = predict(t)[2].mean().item()
    return (out[3] - out[4]) / MMHG_TO_DYN_CM2


def score(K_pred_cm2, hvpg_pred, case):
    return {
        "K_pred_cm2": K_pred_cm2,
        "K_pred_m2": None if K_pred_cm2 is None else K_pred_cm2 / M2_TO_CM2,
        "K_true_m2": case.K_gt_m2,
        "K_rel_err": None if K_pred_cm2 is None
                     else abs(K_pred_cm2 - case.K_gt_cm2) / case.K_gt_cm2,
        "K_ratio_to_gt": None if K_pred_cm2 is None else K_pred_cm2 / case.K_gt_cm2,
        "hvpg_pred_mmhg": hvpg_pred,
        "hvpg_true_mmhg": case.hvpg_true_mmhg,
        "hvpg_abs_err_mmhg": abs(hvpg_pred - case.hvpg_true_mmhg),
        "hvpg_rel_err": abs(hvpg_pred - case.hvpg_true_mmhg) / abs(case.hvpg_true_mmhg),
    }


def data_loss(predict, case, device):
    total = 0.0
    for _name, xy, uvp, mask in case.obs:
        x = torch.tensor(xy, dtype=torch.float32, device=device)
        y = torch.tensor(uvp, dtype=torch.float32, device=device)
        u, v, p = predict(x)
        terms = []
        if mask[0]: terms.append(((u - y[:, 0:1]) / case.u_ref).pow(2).mean())
        if mask[1]: terms.append(((v - y[:, 1:2]) / case.u_ref).pow(2).mean())
        if mask[2]: terms.append(((p - y[:, 2:3]) / case.p_ref).pow(2).mean())
        total = total + sum(terms)
    return total


def gauge_loss(predict, case, device):
    x = torch.tensor(case.gauge_xy, dtype=torch.float32, device=device)
    return (predict(x)[2].mean() / case.p_ref).pow(2)
