from __future__ import annotations

import numpy as np
import torch

import common as C
from vanilla_pinn import SingleMLP, width_for_budget


def run(case, seed=0, epochs=25000, device=None, layers=4, target_params=35000,
        lr=1e-3, lam_data=10.0, lam_gauge=10.0, log_every=5000):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    all_xy = np.concatenate(list(case.domain_xy.values()), axis=0)
    lo, hi = all_xy.min(axis=0), all_xy.max(axis=0)
    width = width_for_budget(target_params, layers)
    model = SingleMLP(lo, hi, width, layers, case.u_ref, case.p_ref).to(device)
    n_par = sum(p.numel() for p in model.parameters())

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    predict = lambda xy: model(xy)

    hist = []
    for step in range(1, epochs + 1):
        opt.zero_grad()
        d_loss = C.data_loss(predict, case, device)
        g_loss = C.gauge_loss(predict, case, device)
        total = lam_data * d_loss + lam_gauge * g_loss
        total.backward()
        opt.step()
        if step % log_every == 0 or step == 1:
            hist.append({"step": step, "total": total.item(), "data": float(d_loss)})
            print(f"  [mlp {case.name} s{seed}] step {step:6d}  total={total.item():.4e}",
                  flush=True)

    res = C.score(None, C.hvpg_from_model(predict, case, device), case)
    res.update(method="blackbox_mlp", dataset=case.name, seed=seed, epochs=epochs,
               n_params=n_par, width=width, final_total_loss=hist[-1]["total"],
               final_pde_residual=None, history=hist)
    return res
