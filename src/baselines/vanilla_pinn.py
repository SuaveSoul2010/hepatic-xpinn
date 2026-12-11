from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

import common as C

N_DOMAINS = 4


class SingleMLP(nn.Module):

    def __init__(self, lo, hi, width, layers, u_scale, p_scale, n_indicator=0):
        super().__init__()
        self.register_buffer("lo", torch.tensor(lo, dtype=torch.float32))
        self.register_buffer("hi", torch.tensor(hi, dtype=torch.float32))
        self.register_buffer("u_scale", torch.tensor(float(u_scale)))
        self.register_buffer("p_scale", torch.tensor(float(p_scale)))
        dims = [2 + n_indicator] + [width] * layers + [3]
        self.linears = nn.ModuleList(nn.Linear(dims[i], dims[i + 1])
                                     for i in range(len(dims) - 1))
        for lin in self.linears:
            nn.init.xavier_normal_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, xy, onehot=None):
        rng = torch.where(self.hi - self.lo == 0, torch.ones_like(self.hi), self.hi - self.lo)
        h = 2.0 * (xy - self.lo) / rng - 1.0
        if onehot is not None:
            h = torch.cat([h, onehot], dim=-1)
        for lin in self.linears[:-1]:
            h = torch.tanh(lin(h))
        out = self.linears[-1](h)
        return out[..., 0:1] * self.u_scale, out[..., 1:2] * self.u_scale, out[..., 2:3] * self.p_scale


def width_for_budget(target, layers, in_dim=2, out_dim=3):
    best, best_err = 2, None
    for w in range(2, 400):
        dims = [in_dim] + [w] * layers + [out_dim]
        n = sum((dims[i] + 1) * dims[i + 1] for i in range(len(dims) - 1))
        err = abs(n - target)
        if best_err is None or err < best_err:
            best, best_err = w, err
    return best


def _grad(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True, retain_graph=True)[0]


def residual(model, xy, K, brinkman, source=None):
    xy = xy.clone().requires_grad_(True)
    u, v, p = model(xy)
    gu = _grad(u, xy); u_x, u_y = gu[..., 0:1], gu[..., 1:2]
    gv = _grad(v, xy); v_x, v_y = gv[..., 0:1], gv[..., 1:2]
    gp = _grad(p, xy); p_x, p_y = gp[..., 0:1], gp[..., 1:2]
    u_xx = _grad(u_x, xy)[..., 0:1]; u_yy = _grad(u_y, xy)[..., 1:2]
    v_xx = _grad(v_x, xy)[..., 0:1]; v_yy = _grad(v_y, xy)[..., 1:2]

    f_mass = u_x + v_y if source is None else u_x + v_y - source
    if brinkman:
        f_x = p_x + (C.MU / K) * u - C.MU * (u_xx + u_yy)
        f_y = p_y + (C.MU / K) * v - C.MU * (v_xx + v_yy)
    else:
        f_x = C.RHO * (u * u_x + v * u_y) + p_x - C.MU * (u_xx + u_yy)
        f_y = C.RHO * (u * v_x + v * v_y) + p_y - C.MU * (v_xx + v_yy)
    return f_mass, f_x, f_y


def run(case, seed=0, epochs=25000, device=None, n_coll=2000, layers=4,
        target_params=35000, lr=1e-3, k_lr=2e-2, use_source=False,
        lam_pde=1.0, lam_data=10.0, lam_gauge=10.0, lam_kprior=100.0,
        log_every=5000, checkpoint_dir=None, checkpoint_every=5000,
        resume_from=None, domain_indicator=False, interface_weight=0.0, n_interface=400):
    if interface_weight and not domain_indicator:
        raise ValueError("interface_weight needs domain_indicator: one smooth network is continuous already")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    all_xy = np.concatenate(list(case.domain_xy.values()), axis=0)
    lo, hi = all_xy.min(axis=0), all_xy.max(axis=0)
    n_ind = N_DOMAINS if domain_indicator else 0
    width = width_for_budget(target_params, layers, in_dim=2 + n_ind)
    model = SingleMLP(lo, hi, width, layers, case.u_ref, case.p_ref,
                      n_indicator=n_ind).to(device)
    n_par = sum(p.numel() for p in model.parameters())

    log_K = torch.tensor([np.log10(C.K_INIT_CM2)], dtype=torch.float32,
                         device=device, requires_grad=True)
    opt = torch.optim.Adam([{"params": model.parameters(), "lr": lr},
                            {"params": [log_K], "lr": k_lr}])
    eye = torch.eye(N_DOMAINS, device=device)
    if domain_indicator:
        labels = np.concatenate([np.full(len(v), d - 1) for d, v in case.domain_xy.items()])
        tree = cKDTree(all_xy)

        def predict(xy):
            lab = labels[tree.query(xy.detach().cpu().numpy())[1]]
            return model(xy, eye[torch.as_tensor(lab, device=device)])

        def net_for(did):
            return lambda xy: model(xy, eye[did - 1].expand(xy.shape[0], -1))
    else:
        predict = lambda xy: model(xy)
        net_for = lambda did: model
    rng = np.random.default_rng(seed)
    pts = {d: torch.tensor(v, dtype=torch.float32, device=device)
           for d, v in case.domain_xy.items()}
    src = {d: torch.tensor(v, dtype=torch.float32, device=device)
           for d, v in case.domain_source.items()}
    ifc = [(a, b, torch.tensor(xy, dtype=torch.float32, device=device))
           for _nm, a, b, xy in case.interfaces] if interface_weight else []

    start_step = 0
    if resume_from is not None:
        ck = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        with torch.no_grad():
            log_K.copy_(ck["log_K"].to(device))
        opt.load_state_dict(ck["optimizer"])     # keep Adam moments across the join
        start_step = int(ck["step"])
        print(f"  resumed from {resume_from} at step {start_step}", flush=True)

    def _save(step):
        if checkpoint_dir is None:
            return
        d = Path(checkpoint_dir); d.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "log_K": log_K.detach().cpu(),
                    "optimizer": opt.state_dict(), "step": step,
                    "width": width, "layers": layers}, d / f"vpinn_step{step}.pt")

    hist = []
    for step in range(start_step + 1, epochs + 1):
        opt.zero_grad()
        K = torch.pow(10.0, log_K)
        pde = 0.0
        for did in (1, 2, 3, 4):
            idx = torch.tensor(rng.choice(len(case.domain_xy[did]),
                                          size=min(n_coll, len(case.domain_xy[did])),
                                          replace=False), device=device)
            fm, fx, fy = residual(net_for(did), pts[did][idx], K, brinkman=(did == 3),
                                  source=src[did][idx] if use_source else None)
            pde = pde + ((fm / case.mass_scale).pow(2)
                         + (fx / case.momentum_scale).pow(2)
                         + (fy / case.momentum_scale).pow(2)).mean()
        d_loss = C.data_loss(predict, case, device)
        g_loss = C.gauge_loss(predict, case, device)
        prior = (torch.clamp(C.K_LOG10_LO - log_K, min=0).pow(2)
                 + torch.clamp(log_K - C.K_LOG10_HI, min=0).pow(2)).sum()
        total = lam_pde * pde + lam_data * d_loss + lam_gauge * g_loss + lam_kprior * prior
        if interface_weight:
            i_loss = 0.0
            for a, b, xy in ifc:
                j = torch.tensor(rng.choice(len(xy), size=min(n_interface, len(xy)), replace=False),
                                 device=device)
                ua, va, pa = net_for(a)(xy[j]); ub, vb, pb = net_for(b)(xy[j])
                i_loss = i_loss + (((ua - ub) / case.u_ref).pow(2).mean()
                                   + ((va - vb) / case.u_ref).pow(2).mean()
                                   + ((pa - pb) / case.p_ref).pow(2).mean())
            total = total + interface_weight * i_loss
        total.backward()
        opt.step()

        if step % log_every == 0 or step == 1:
            hist.append({"step": step, "total": total.item(), "pde": pde.detach().item(),
                         "log10_K": log_K.item()})
            print(f"  [vpinn {case.name} s{seed}] step {step:6d}  total={total.item():.4e}"
                  f"  pde={pde.detach().item():.4e}  K={10**log_K.item():.4e} cm^2", flush=True)
        if checkpoint_every and (step % checkpoint_every == 0 or step == epochs):
            _save(step)

    K_pred = 10.0 ** log_K.item()
    res = C.score(K_pred, C.hvpg_from_model(predict, case, device), case)
    method = "vanilla_pinn" if not domain_indicator else (
        "vanilla_pinn_indicator_iface" if interface_weight else "vanilla_pinn_indicator")
    res.update(method=method, interface_weight=interface_weight,
               dataset=case.name, seed=seed, epochs=epochs,
               n_params=n_par, width=width, final_total_loss=hist[-1]["total"] if hist else None,
               final_pde_residual=hist[-1]["pde"] if hist else None, history=hist)
    return res
