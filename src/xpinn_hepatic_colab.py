# -*- coding: utf-8 -*-
# Inverse XPINN for hepatic microcirculation

import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 0
torch.manual_seed(SEED)
print("device:", device)

# 1. Configuration

class CFG:
    def __init__(self):
        # Fluid properties
        self.RHO = 1.06           # g/cm^3
        self.MU = 0.035            # Poise = g/(cm*s)

        self.K_INIT = 1.0           # cm^2

        # Dataset units -> CGS
        self.UM_TO_CM = 1.0e-4
        self.M_TO_CM = 100.0
        self.PA_TO_DYN_CM2 = 10.0
        self.M2_TO_CM2 = 1.0e4
        self.MMHG_TO_DYN_CM2 = 1333.22

        # Dataset and observations
        self.NPZ_PATH = "hepatic_xpinn_dataset.npz"
        self.N_SPARSE_INLET = 20            # observed points on each inlet
        self.N_SPARSE_OUTLET = 50           # velocity-only points in the central vein

        # Gauge: mean central-vein pressure is pinned to zero
        self.N_GAUGE = 400
        self.LAMBDA_GAUGE = 10.0

        # Soft prior on log10 K, zero inside this range
        self.K_LOG10_LO = -14.0   # 1e-14 cm^2
        self.K_LOG10_HI = -6.0     # 1e-6 cm^2
        self.LAMBDA_K_PRIOR = 100.0

        # Grad-div coefficient, read from the dataset
        self.GRAD_DIV_GAMMA = 0.0

        # Network architecture
        self.HIDDEN_LAYERS = 4
        self.IN_DIM = 3                # (x, y, t)
        self.OUT_DIM = 3                # (u, v, p)
        self.N_SUBNETS = 4
        self.TARGET_TOTAL_PARAMS = 35000   # across all four networks

        # Points drawn per training step
        self.N_COLLOCATION = 2000
        self.N_INTERFACE = 400
        self.N_DATA = 400   # every observation, every step

        # Loss weights
        self.LAMBDA_PDE = 1.0
        self.LAMBDA_INTERFACE = 10.0
        self.LAMBDA_DATA = 10.0

        # Adam
        self.ADAM_LR = 1.0e-3
        self.K_LR = 2.0e-2    # separate learning rate for log10 K
        self.epochs = 50000
        self.LOG_EVERY = 50
        self.CHECKPOINT_EVERY = 1000
        self.CHECKPOINT_DIR = "checkpoints"

        # L-BFGS, on one fixed batch
        self.LBFGS_MAX_ITER = 15000
        self.LBFGS_LR = 1.0
        self.LBFGS_HISTORY_SIZE = 50
        self.LBFGS_N_COLL = 4000
        self.LBFGS_N_INTERFACE = 800
        self.LBFGS_N_GAUGE = 800
        self.LBFGS_N_DATA = 100000

        # Reference scales, set in load_case, so pressure doesn't swamp velocity
        self.L_REF_CM = 400.0 * self.UM_TO_CM
        self.U_REF_CM_S = 600.0 * self.UM_TO_CM
        self.P_REF_DYN_CM2 = 3.006 * self.MMHG_TO_DYN_CM2
        self.MASS_RESIDUAL_SCALE = self.U_REF_CM_S / self.L_REF_CM
        self.MOMENTUM_RESIDUAL_SCALE = self.P_REF_DYN_CM2 / self.L_REF_CM


cfg = CFG()
print("config ready (placeholder reference scales, overwritten in Section 2)")

# 2. Data

# Points with optional measured (u, v, p); the mask marks which were measured
class PointCloud:
    def __init__(self, xyt, uvp=None, component_mask=(True, True, True)):
        self.xyt = torch.as_tensor(np.asarray(xyt), dtype=torch.float32, device=device)
        self.uvp = None if uvp is None else torch.as_tensor(np.asarray(uvp), dtype=torch.float32, device=device)
        self.component_mask = component_mask
        assert self.xyt.ndim == 2 and self.xyt.shape[1] == 3, "xyt must be (N,3): columns (x,y,t) in cm,cm,s"
        if self.uvp is not None:
            assert self.uvp.shape == self.xyt.shape, "uvp must be (N,3): columns (u,v,p) in cm/s,cm/s,dyn/cm^2"

    def __call__(self, n, generator=None):
        n_available = self.xyt.shape[0]
        if n >= n_available:
            xyt = self.xyt
        else:
            idx = torch.randint(0, n_available, (n,), generator=generator)
            xyt = self.xyt[idx]
        if self.uvp is None:
            return xyt
        uvp = self.uvp if n >= n_available else self.uvp[idx]
        return xyt, uvp

# um -> cm, t = 0 (steady flow)
def _xy_um_to_xyt_cm(xy_um):
    xy_cm = xy_um * cfg.UM_TO_CM
    t = np.zeros((xy_cm.shape[0], 1))
    return np.concatenate([xy_cm, t], axis=1)


# m/s and Pa -> cm/s and dyn/cm^2
def _uvp_to_cgs(u_v_m_s, p_pa):
    uv_cgs = u_v_m_s * cfg.M_TO_CM
    p_cgs = (p_pa * cfg.PA_TO_DYN_CM2).reshape(-1, 1)
    return np.concatenate([uv_cgs, p_cgs], axis=1)


def domain_source_from_npz(name):
    d = DATA["domains"][name]
    return PointCloud(_xy_um_to_xyt_cm(d["xy"]))


def interface_source_from_npz(name):
    d = DATA["interfaces"][name]
    return PointCloud(_xy_um_to_xyt_cm(d["xy"]))


def sparse_inlet_source_from_npz(name, n_sparse, seed=0):
    d = DATA["interfaces"][name]
    rng_np = np.random.default_rng(seed)
    idx = rng_np.choice(len(d["xy"]), size=n_sparse, replace=False)
    xyt = _xy_um_to_xyt_cm(d["xy"][idx])
    uvp = _uvp_to_cgs(d["u_gt"][idx], d["p_gt"][idx])
    return PointCloud(xyt, uvp=uvp)


# Central vein: velocity only, like a Doppler exam
def sparse_outlet_doppler_source_from_npz(n_sparse, seed=3):
    d = DATA["domains"]["central"]
    rng_np = np.random.default_rng(seed)
    idx = rng_np.choice(len(d["xy"]), size=n_sparse, replace=False)
    xyt = _xy_um_to_xyt_cm(d["xy"][idx])
    uvp = _uvp_to_cgs(d["u_gt"][idx], d["p_gt"][idx])
    return PointCloud(xyt, uvp=uvp, component_mask=(True, True, False))


def domain_bounds_cm_from_npz(name):
    xy_cm = DATA["domains"][name]["xy"] * cfg.UM_TO_CM
    return {
        "x": (float(xy_cm[:, 0].min()), float(xy_cm[:, 0].max())),
        "y": (float(xy_cm[:, 1].min()), float(xy_cm[:, 1].max())),
        "t": (0.0, 0.0),
    }


# Domains: 1 hepatic artery, 2 portal vein, 3 sinusoidal bed, 4 central vein
_NAME_BY_ID = {1: "artery", 2: "portal", 3: "sinusoid", 4: "central"}


# Load a dataset and reset the globals that depend on it
def load_case(npz_path):
    global DATA, K_GT_M2, K_GT_CM2, DIAGNOSTICS
    global DOMAIN_SOURCES, INTERFACE_SOURCES, SPARSE_DATA_SOURCES, DOMAIN_BOUNDS_CM

    if not os.path.exists(npz_path):
        try:
            from google.colab import files  # noqa: F401
            print(f"'{npz_path}' not found. Upload it now:")
            uploaded = files.upload()
            npz_path = next(iter(uploaded))
        except ImportError:
            raise FileNotFoundError(
                f"'{npz_path}' not found. Place the dataset file next to this "
                f"notebook (or pass the correct path to load_case) before running this cell."
            )

    cfg.NPZ_PATH = npz_path
    _npz = np.load(npz_path, allow_pickle=True)
    DATA = _npz["data"].item()
    K_GT_M2 = float(_npz["K_gt"])
    K_GT_CM2 = K_GT_M2 * cfg.M2_TO_CM2
    DIAGNOSTICS = _npz["diagnostics"].item()

    cfg.GRAD_DIV_GAMMA = float(_npz["grad_div_gamma"]) if "grad_div_gamma" in _npz else 0.0

    DOMAIN_SOURCES = {d: domain_source_from_npz(name) for d, name in _NAME_BY_ID.items()}

    INTERFACE_SOURCES = [
        ("I_1_3", 1, 3, interface_source_from_npz("artery_sinusoid")),
        ("I_2_3", 2, 3, interface_source_from_npz("portal_sinusoid")),
        ("I_3_4", 3, 4, interface_source_from_npz("sinusoid_central")),
    ]

    SPARSE_DATA_SOURCES = [
        ("inlet_1", 1, sparse_inlet_source_from_npz("artery_trunk", cfg.N_SPARSE_INLET, seed=0)),
        ("inlet_2", 2, sparse_inlet_source_from_npz("portal_trunk", cfg.N_SPARSE_INLET, seed=1)),
        ("outlet_1", 4, sparse_outlet_doppler_source_from_npz(cfg.N_SPARSE_OUTLET, seed=3)),
    ]

    DOMAIN_BOUNDS_CM = {d: domain_bounds_cm_from_npz(name) for d, name in _NAME_BY_ID.items()}

    # Loss reference scales
    cfg.U_REF_CM_S = DIAGNOSTICS["peak_speed_um_per_s"] * cfg.UM_TO_CM
    cfg.P_REF_DYN_CM2 = DIAGNOSTICS["portal_to_central_pa"] * cfg.PA_TO_DYN_CM2
    all_x_cm = np.concatenate([DATA["domains"][n]["xy"][:, 0] for n in _NAME_BY_ID.values()]) * cfg.UM_TO_CM
    cfg.L_REF_CM = float(all_x_cm.max() - all_x_cm.min())
    cfg.MASS_RESIDUAL_SCALE = cfg.U_REF_CM_S / cfg.L_REF_CM
    cfg.MOMENTUM_RESIDUAL_SCALE = cfg.P_REF_DYN_CM2 / cfg.L_REF_CM

    print(f"loaded {npz_path}")
    print(f"K_gt = {K_GT_M2:.4e} m^2 = {K_GT_CM2:.4e} cm^2")
    print(f"peak speed {DIAGNOSTICS['peak_speed_um_per_s']:.1f} um/s   "
          f"portal-central drop {DIAGNOSTICS['portal_to_central_mmhg']:.3f} mmHg")
    print(f"grad_div_gamma = {cfg.GRAD_DIV_GAMMA}"
          f"{' (no stabilization term, unchanged residual)' if cfg.GRAD_DIV_GAMMA == 0.0 else ' (stabilization term active)'}")
    print("DOMAIN_SOURCES:", {d: DOMAIN_SOURCES[d].xyt.shape[0] for d in DOMAIN_SOURCES})
    print("INTERFACE_SOURCES:", {n: s.xyt.shape[0] for n, *_, s in INTERFACE_SOURCES})
    print("SPARSE_DATA_SOURCES:", {n: s.xyt.shape[0] for n, _, s in SPARSE_DATA_SOURCES})
    print(f"U_REF={cfg.U_REF_CM_S:.4e} cm/s  P_REF={cfg.P_REF_DYN_CM2:.4e} dyn/cm^2  L_REF={cfg.L_REF_CM:.4e} cm")


load_case(cfg.NPZ_PATH)

# 3. Networks

class DomainMLP(nn.Module):
    def __init__(self, bounds, hidden_width, hidden_layers=cfg.HIDDEN_LAYERS,
                 in_dim=cfg.IN_DIM, out_dim=cfg.OUT_DIM, u_scale=1.0, p_scale=1.0):
        super().__init__()
        lo = torch.tensor([bounds["x"][0], bounds["y"][0], bounds["t"][0]], dtype=torch.float32)
        hi = torch.tensor([bounds["x"][1], bounds["y"][1], bounds["t"][1]], dtype=torch.float32)
        self.register_buffer("lo", lo)
        self.register_buffer("hi", hi)
        # Output scales, saved with the checkpoint
        self.register_buffer("u_scale", torch.tensor(float(u_scale)))
        self.register_buffer("p_scale", torch.tensor(float(p_scale)))

        dims = [in_dim] + [hidden_width] * hidden_layers + [out_dim]
        self.linears = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1))
        self.activation = torch.tanh
        self._init_weights()

    def _init_weights(self):
        for lin in self.linears:
            nn.init.xavier_normal_(lin.weight)
            nn.init.zeros_(lin.bias)

    def normalize(self, xyt):
        rng = self.hi - self.lo
        rng = torch.where(rng == 0, torch.ones_like(rng), rng)
        return 2.0 * (xyt - self.lo) / rng - 1.0

    def forward(self, xyt):
        h = self.normalize(xyt)
        for lin in self.linears[:-1]:
            h = self.activation(lin(h))
        out = self.linears[-1](h)
        u = out[..., 0:1] * self.u_scale
        v = out[..., 1:2] * self.u_scale
        p = out[..., 2:3] * self.p_scale
        return u, v, p


def count_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _width_param_count(hidden_width, hidden_layers=cfg.HIDDEN_LAYERS,
                        in_dim=cfg.IN_DIM, out_dim=cfg.OUT_DIM, n_nets=cfg.N_SUBNETS):
    dims = [in_dim] + [hidden_width] * hidden_layers + [out_dim]
    per_net = sum((dims[i] + 1) * dims[i + 1] for i in range(len(dims) - 1))
    return per_net * n_nets


def find_width_for_budget(target=cfg.TARGET_TOTAL_PARAMS, search_range=(2, 200)):
    best_w, best_diff = None, None
    for w in range(search_range[0], search_range[1] + 1):
        diff = abs(_width_param_count(w) - target)
        if best_diff is None or diff < best_diff:
            best_w, best_diff = w, diff
    return best_w


def build_networks(hidden_width=None):
    if hidden_width is None:
        hidden_width = find_width_for_budget()

    nets = {}
    for domain_id in (1, 2, 3, 4):
        nets[domain_id] = DomainMLP(DOMAIN_BOUNDS_CM[domain_id], hidden_width,
                                     u_scale=cfg.U_REF_CM_S, p_scale=cfg.P_REF_DYN_CM2).to(device)

    total = sum(count_params(net) for net in nets.values())
    print(f"hidden_width={hidden_width}  params/net={count_params(nets[1])}  "
          f"total={total} (+log10(K) = {total + 1})  target={cfg.TARGET_TOTAL_PARAMS}")
    return nets, hidden_width


nets, hidden_width = build_networks()

# 4. Physics residuals

def _grad(y, x):
    return torch.autograd.grad(
        y, x, grad_outputs=torch.ones_like(y), create_graph=True, retain_graph=True
    )[0]


def navier_stokes_residual(net, xyt, rho, mu, grad_div_gamma=0.0):
    xyt = xyt.clone().requires_grad_(True)
    u, v, p = net(xyt)

    grad_u = _grad(u, xyt); u_x, u_y = grad_u[..., 0:1], grad_u[..., 1:2]
    grad_v = _grad(v, xyt); v_x, v_y = grad_v[..., 0:1], grad_v[..., 1:2]
    grad_p = _grad(p, xyt); p_x, p_y = grad_p[..., 0:1], grad_p[..., 1:2]

    grad_u_x = _grad(u_x, xyt); u_xx, u_xy = grad_u_x[..., 0:1], grad_u_x[..., 1:2]
    grad_u_y = _grad(u_y, xyt); u_yy = grad_u_y[..., 1:2]
    grad_v_x = _grad(v_x, xyt); v_xx = grad_v_x[..., 0:1]
    grad_v_y = _grad(v_y, xyt); v_yx, v_yy = grad_v_y[..., 0:1], grad_v_y[..., 1:2]

    f_mass = u_x + v_y
    f_x = rho * (u * u_x + v * u_y) + p_x - mu * (u_xx + u_yy) - grad_div_gamma * mu * (u_xx + v_yx)
    f_y = rho * (u * v_x + v * v_y) + p_y - mu * (v_xx + v_yy) - grad_div_gamma * mu * (u_xy + v_yy)
    return f_mass, f_x, f_y


def brinkman_darcy_residual(net, xyt, mu, K, grad_div_gamma=0.0):
    xyt = xyt.clone().requires_grad_(True)
    u, v, p = net(xyt)

    grad_u = _grad(u, xyt); u_x, u_y = grad_u[..., 0:1], grad_u[..., 1:2]
    grad_v = _grad(v, xyt); v_x, v_y = grad_v[..., 0:1], grad_v[..., 1:2]
    grad_p = _grad(p, xyt); p_x, p_y = grad_p[..., 0:1], grad_p[..., 1:2]

    grad_u_x = _grad(u_x, xyt); u_xx, u_xy = grad_u_x[..., 0:1], grad_u_x[..., 1:2]
    grad_u_y = _grad(u_y, xyt); u_yy = grad_u_y[..., 1:2]
    grad_v_x = _grad(v_x, xyt); v_xx = grad_v_x[..., 0:1]
    grad_v_y = _grad(v_y, xyt); v_yx, v_yy = grad_v_y[..., 0:1], grad_v_y[..., 1:2]

    f_mass = u_x + v_y
    f_x = p_x + (mu / K) * u - mu * (u_xx + u_yy) - grad_div_gamma * mu * (u_xx + v_yx)
    f_y = p_y + (mu / K) * v - mu * (v_xx + v_yy) - grad_div_gamma * mu * (u_xy + v_yy)
    return f_mass, f_x, f_y


def pde_residual(domain_id, net, xyt, rho, mu, K=None, grad_div_gamma=0.0):
    if domain_id == 3:
        assert K is not None, "domain 3 (Brinkman-Darcy) requires K"
        return brinkman_darcy_residual(net, xyt, mu, K, grad_div_gamma=grad_div_gamma)
    return navier_stokes_residual(net, xyt, rho, mu, grad_div_gamma=grad_div_gamma)

# 5. Losses

def pde_loss(nets, log10_K, n_coll, generator=None, points=None):
    K = torch.pow(10.0, log10_K)
    per_domain = {}
    for domain_id, net in nets.items():
        xyt = points[domain_id] if points is not None else DOMAIN_SOURCES[domain_id](n_coll, generator=generator)
        f_mass, f_x, f_y = pde_residual(domain_id, net, xyt, cfg.RHO, cfg.MU, K=K, grad_div_gamma=cfg.GRAD_DIV_GAMMA)
        f_mass_n = f_mass / cfg.MASS_RESIDUAL_SCALE
        f_x_n = f_x / cfg.MOMENTUM_RESIDUAL_SCALE
        f_y_n = f_y / cfg.MOMENTUM_RESIDUAL_SCALE
        per_domain[domain_id] = (f_mass_n.pow(2) + f_x_n.pow(2) + f_y_n.pow(2)).mean()
    return sum(per_domain.values()), per_domain


def interface_loss(nets, n_interface, generator=None, points=None):
    per_interface = {}
    for name, domain_a, domain_b, sampler in INTERFACE_SOURCES:
        xyt = points[name] if points is not None else sampler(n_interface, generator=generator)
        u_a, v_a, p_a = nets[domain_a](xyt)
        u_b, v_b, p_b = nets[domain_b](xyt)
        loss = (
            ((u_a - u_b) / cfg.U_REF_CM_S).pow(2).mean()
            + ((v_a - v_b) / cfg.U_REF_CM_S).pow(2).mean()
            + ((p_a - p_b) / cfg.P_REF_DYN_CM2).pow(2).mean()
        )
        per_interface[name] = loss
    return sum(per_interface.values()), per_interface


def data_loss(nets, n_data, generator=None, points=None):
    per_source = {}
    for source_name, domain_id, sampler in SPARSE_DATA_SOURCES:
        xyt, uvp_true = points[source_name] if points is not None else sampler(n_data, generator=generator)
        u_true, v_true, p_true = uvp_true[:, 0:1], uvp_true[:, 1:2], uvp_true[:, 2:3]
        u_pred, v_pred, p_pred = nets[domain_id](xyt)
        mask_u, mask_v, mask_p = sampler.component_mask
        terms = []
        if mask_u:
            terms.append(((u_pred - u_true) / cfg.U_REF_CM_S).pow(2).mean())
        if mask_v:
            terms.append(((v_pred - v_true) / cfg.U_REF_CM_S).pow(2).mean())
        if mask_p:
            terms.append(((p_pred - p_true) / cfg.P_REF_DYN_CM2).pow(2).mean())
        per_source[source_name] = sum(terms)
    return sum(per_source.values()), per_source


def gauge_loss(nets, n_gauge, generator=None, points=None):
    xyt = points if points is not None else DOMAIN_SOURCES[4](n_gauge, generator=generator)
    _, _, p_pred = nets[4](xyt)
    return (p_pred.mean() / cfg.P_REF_DYN_CM2).pow(2)


def k_prior_loss(log10_K):
    lo_violation = torch.clamp(cfg.K_LOG10_LO - log10_K, min=0.0)
    hi_violation = torch.clamp(log10_K - cfg.K_LOG10_HI, min=0.0)
    return (lo_violation.pow(2) + hi_violation.pow(2)).sum()


def total_loss(nets, log10_K, generator=None, points=None):
    if points is None:
        l_pde, per_domain = pde_loss(nets, log10_K, cfg.N_COLLOCATION, generator)
        l_int, per_interface = interface_loss(nets, cfg.N_INTERFACE, generator)
        l_data, per_source = data_loss(nets, cfg.N_DATA, generator)
        l_gauge = gauge_loss(nets, cfg.N_GAUGE, generator)
    else:
        l_pde, per_domain = pde_loss(nets, log10_K, None, points=points["domain"])
        l_int, per_interface = interface_loss(nets, None, points=points["interface"])
        l_data, per_source = data_loss(nets, None, points=points["data"])
        l_gauge = gauge_loss(nets, None, points=points["gauge"])
    l_k_prior = k_prior_loss(log10_K)

    total = (
        cfg.LAMBDA_PDE * l_pde
        + cfg.LAMBDA_INTERFACE * l_int
        + cfg.LAMBDA_DATA * l_data
        + cfg.LAMBDA_GAUGE * l_gauge
        + cfg.LAMBDA_K_PRIOR * l_k_prior
    )

    breakdown = {
        "pde_total": l_pde.item(), "interface_total": l_int.item(), "data_total": l_data.item(),
        "gauge": l_gauge.item(), "k_prior": l_k_prior.item(),
        **{f"pde_{k}": v.item() for k, v in per_domain.items()},
        **{f"int_{k}": v.item() for k, v in per_interface.items()},
        **{f"data_{k}": v.item() for k, v in per_source.items()},
    }
    return total, breakdown

# 6. Training

def train_xpinn(nets, log10_K, epochs=None, lr=None, k_lr=None, seed=SEED, log_every=None, start_epoch=0):
    epochs = cfg.epochs if epochs is None else epochs
    lr = cfg.ADAM_LR if lr is None else lr
    k_lr = cfg.K_LR if k_lr is None else k_lr
    log_every = cfg.LOG_EVERY if log_every is None else log_every

    generator = torch.Generator().manual_seed(seed)
    net_params = []
    for net in nets.values():
        net_params += list(net.parameters())

    optimizer = torch.optim.Adam([
        {"params": net_params, "lr": lr},
        {"params": [log10_K], "lr": k_lr},
    ])

    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    history = []
    t0 = time.time()
    for step in range(1, epochs + 1):
        epoch = start_epoch + step
        optimizer.zero_grad()
        loss, breakdown = total_loss(nets, log10_K, generator=generator)
        loss.backward()
        optimizer.step()

        if step % log_every == 0 or step == 1:
            elapsed = time.time() - t0
            K_now = (10.0 ** log10_K.item())
            print(f"[epoch {epoch:6d} (step {step}/{epochs})] total={loss.item():.4e}  "
                  f"pde={breakdown['pde_total']:.4e}  interface={breakdown['interface_total']:.4e}  "
                  f"data={breakdown['data_total']:.4e}  gauge={breakdown['gauge']:.4e}  "
                  f"k_prior={breakdown['k_prior']:.4e}  K={K_now:.6e} cm^2  ({elapsed:.1f}s)")
            history.append({"epoch": epoch, "loss": loss.item(), "K": K_now, **breakdown})

        if step % cfg.CHECKPOINT_EVERY == 0 or step == epochs:
            save_checkpoint(nets, log10_K, hidden_width, epoch)

    print(f"Training complete at epoch {start_epoch + epochs}. "
          f"Final K = {10.0 ** log10_K.item():.6e} cm^2 (true K_gt = {K_GT_CM2:.6e} cm^2)")
    return history


def save_checkpoint(nets, log10_K, hidden_width, epoch):
    path = os.path.join(cfg.CHECKPOINT_DIR, f"xpinn_epoch{epoch}.pt")
    torch.save({
        "epoch": epoch, "hidden_width": hidden_width, "log10_K": log10_K.detach().clone(),
        **{f"net{d}": net.state_dict() for d, net in nets.items()},
    }, path)
    print(f"  -> saved checkpoint {path}")


def load_checkpoint(path):
    ckpt = torch.load(path, map_location=device)
    loaded_nets, loaded_hw = build_networks(hidden_width=ckpt["hidden_width"])
    for d, net in loaded_nets.items():
        net.load_state_dict(ckpt[f"net{d}"])
    loaded_log10_K = ckpt["log10_K"].clone().to(device).requires_grad_(True)
    return loaded_nets, loaded_log10_K, loaded_hw, ckpt["epoch"]


log10_K = torch.tensor([0.0], requires_grad=True, device=device)   # K starts at 1 cm^2

# 6b. L-BFGS fine-tuning

def sample_fixed_batch(n_coll, n_interface, n_data, n_gauge, seed=999):
    generator = torch.Generator().manual_seed(seed)
    domain_pts = {d: DOMAIN_SOURCES[d](n_coll, generator=generator) for d in DOMAIN_SOURCES}
    interface_pts = {name: sampler(n_interface, generator=generator) for name, _, _, sampler in INTERFACE_SOURCES}
    data_pts = {name: sampler(n_data, generator=generator) for name, _, sampler in SPARSE_DATA_SOURCES}
    gauge_pts = DOMAIN_SOURCES[4](n_gauge, generator=generator)
    return {"domain": domain_pts, "interface": interface_pts, "data": data_pts, "gauge": gauge_pts}


def train_xpinn_lbfgs(nets, log10_K, max_iter=None, lr=None, history_size=None,
                       n_coll=None, n_interface=None, n_data=None, n_gauge=None,
                       log_every=None, seed=SEED, start_epoch=0):
    max_iter = cfg.LBFGS_MAX_ITER if max_iter is None else max_iter
    lr = cfg.LBFGS_LR if lr is None else lr
    history_size = cfg.LBFGS_HISTORY_SIZE if history_size is None else history_size
    n_coll = cfg.LBFGS_N_COLL if n_coll is None else n_coll
    n_interface = cfg.LBFGS_N_INTERFACE if n_interface is None else n_interface
    n_data = cfg.LBFGS_N_DATA if n_data is None else n_data
    n_gauge = cfg.LBFGS_N_GAUGE if n_gauge is None else n_gauge
    log_every = cfg.LOG_EVERY if log_every is None else log_every

    batch = sample_fixed_batch(n_coll, n_interface, n_data, n_gauge, seed=seed)

    params = []
    for net in nets.values():
        params += list(net.parameters())
    params.append(log10_K)

    optimizer = torch.optim.LBFGS(
        params, lr=lr, max_iter=max_iter, history_size=history_size,
        tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe",
    )

    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    history = []
    t0 = time.time()
    call_count = {"n": 0}

    def closure():
        call_count["n"] += 1
        step = call_count["n"]
        optimizer.zero_grad()
        loss, breakdown = total_loss(nets, log10_K, points=batch)
        loss.backward()

        if step % log_every == 0 or step == 1:
            elapsed = time.time() - t0
            epoch = start_epoch + step
            K_now = 10.0 ** log10_K.item()
            print(f"[L-BFGS epoch {epoch:6d} (step {step}, target max_iter={max_iter})] "
                  f"total={loss.item():.4e}  pde={breakdown['pde_total']:.4e}  "
                  f"interface={breakdown['interface_total']:.4e}  data={breakdown['data_total']:.4e}  "
                  f"gauge={breakdown['gauge']:.4e}  k_prior={breakdown['k_prior']:.4e}  "
                  f"K={K_now:.6e} cm^2  ({elapsed:.1f}s)")
            history.append({"epoch": epoch, "loss": loss.item(), "K": K_now, **breakdown})

        if step % cfg.CHECKPOINT_EVERY == 0:
            save_checkpoint(nets, log10_K, hidden_width, start_epoch + step)

        return loss

    optimizer.step(closure)

    final_epoch = start_epoch + call_count["n"]
    save_checkpoint(nets, log10_K, hidden_width, final_epoch)
    print(f"L-BFGS phase complete at epoch {final_epoch} ({call_count['n']} closure evaluations). "
          f"Final K = {10.0 ** log10_K.item():.6e} cm^2 (true K_gt = {K_GT_CM2:.6e} cm^2)")
    return history

# 6c. Adaptive loss weights (optional)

def _flat_grad(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    flat = [g.reshape(-1) for g in grads if g is not None]
    return torch.cat(flat) if flat else None



BASE_ADAPTIVE_WEIGHTS = {"interface": cfg.LAMBDA_INTERFACE, "data": cfg.LAMBDA_DATA, "gauge": cfg.LAMBDA_GAUGE}
# Below this a term counts as converged
CONVERGED_LOSS_FLOOR = 1e-6
MAX_WEIGHT_MULTIPLIER = 100.0


def compute_adaptive_weights(nets, log10_K, prev_weights, alpha=0.1, eps=1e-8):
    net_params = [p for net in nets.values() for p in net.parameters()]

    l_pde, _ = pde_loss(nets, log10_K, cfg.N_COLLOCATION)
    grad_pde = _flat_grad(l_pde, net_params)
    max_pde = grad_pde.abs().max().item() if grad_pde is not None else eps

    l_int, _ = interface_loss(nets, cfg.N_INTERFACE)
    l_data, _ = data_loss(nets, cfg.N_DATA)
    l_gauge = gauge_loss(nets, cfg.N_GAUGE)

    new_weights = dict(prev_weights)
    for name, loss_term in [("interface", l_int), ("data", l_data), ("gauge", l_gauge)]:
        if loss_term.item() < CONVERGED_LOSS_FLOOR:
            continue
        g = _flat_grad(loss_term, net_params)
        mean_g = g.abs().mean().item() if g is not None else eps
        hat_lambda = max_pde / (mean_g + eps)
        base = BASE_ADAPTIVE_WEIGHTS[name]
        hat_lambda = min(max(hat_lambda, base / MAX_WEIGHT_MULTIPLIER), base * MAX_WEIGHT_MULTIPLIER)
        new_weights[name] = (1 - alpha) * prev_weights[name] + alpha * hat_lambda
    return new_weights


def train_xpinn_adaptive(nets, log10_K, epochs=None, lr=None, k_lr=None, seed=SEED,
                          log_every=None, adapt_every=100, alpha=0.1, start_epoch=0):
    epochs = cfg.epochs if epochs is None else epochs
    lr = cfg.ADAM_LR if lr is None else lr
    k_lr = cfg.K_LR if k_lr is None else k_lr
    log_every = cfg.LOG_EVERY if log_every is None else log_every

    generator = torch.Generator().manual_seed(seed)
    net_params = []
    for net in nets.values():
        net_params += list(net.parameters())
    optimizer = torch.optim.Adam([
        {"params": net_params, "lr": lr},
        {"params": [log10_K], "lr": k_lr},
    ])

    weights = dict(BASE_ADAPTIVE_WEIGHTS)

    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    history = []
    t0 = time.time()
    for step in range(1, epochs + 1):
        epoch = start_epoch + step

        if step == 1 or step % adapt_every == 0:
            weights = compute_adaptive_weights(nets, log10_K, weights, alpha=alpha)

        optimizer.zero_grad()
        l_pde, per_domain = pde_loss(nets, log10_K, cfg.N_COLLOCATION, generator)
        l_int, per_interface = interface_loss(nets, cfg.N_INTERFACE, generator)
        l_data, per_source = data_loss(nets, cfg.N_DATA, generator)
        l_gauge = gauge_loss(nets, cfg.N_GAUGE, generator)
        l_k_prior = k_prior_loss(log10_K)

        loss = (
            cfg.LAMBDA_PDE * l_pde
            + weights["interface"] * l_int
            + weights["data"] * l_data
            + weights["gauge"] * l_gauge
            + cfg.LAMBDA_K_PRIOR * l_k_prior
        )
        loss.backward()
        optimizer.step()

        if step % log_every == 0 or step == 1:
            elapsed = time.time() - t0
            K_now = 10.0 ** log10_K.item()
            print(f"[adaptive epoch {epoch:6d} (step {step}/{epochs})] total={loss.item():.4e}  "
                  f"pde={l_pde.item():.4e}  interface={l_int.item():.4e}  data={l_data.item():.4e}  "
                  f"gauge={l_gauge.item():.4e}  K={K_now:.6e} cm^2  "
                  f"lambda[int={weights['interface']:.2e} data={weights['data']:.2e} gauge={weights['gauge']:.2e}]  "
                  f"({elapsed:.1f}s)")
            history.append({"epoch": epoch, "loss": loss.item(), "K": K_now,
                             "pde": l_pde.item(), "interface": l_int.item(), "data": l_data.item(),
                             "gauge": l_gauge.item(), **{f"lambda_{k}": v for k, v in weights.items()}})

        if step % cfg.CHECKPOINT_EVERY == 0 or step == epochs:
            save_checkpoint(nets, log10_K, hidden_width, epoch)

    print(f"Adaptive training complete at epoch {start_epoch + epochs}. "
          f"Final K = {10.0 ** log10_K.item():.6e} cm^2 (true K_gt = {K_GT_CM2:.6e} cm^2)")
    return history, weights

# 7. Run

history_adam = train_xpinn(nets, log10_K, epochs=cfg.epochs)
history_lbfgs = train_xpinn_lbfgs(nets, log10_K, max_iter=cfg.LBFGS_MAX_ITER, start_epoch=cfg.epochs)

# 8. Plot

def evaluate_all_domains(nets, n_per_domain=3000, seed=1):
    generator = torch.Generator().manual_seed(seed)
    xs, ys, us, vs, ps = [], [], [], [], []
    for domain_id, net in nets.items():
        xyt = DOMAIN_SOURCES[domain_id](n_per_domain, generator=generator)
        with torch.no_grad():
            u, v, p = net(xyt)
        xs.append(xyt[:, 0].cpu() / cfg.UM_TO_CM)
        ys.append(xyt[:, 1].cpu() / cfg.UM_TO_CM)
        us.append(u[:, 0].cpu() / cfg.UM_TO_CM)
        vs.append(v[:, 0].cpu() / cfg.UM_TO_CM)
        ps.append(p[:, 0].cpu() / cfg.MMHG_TO_DYN_CM2)
    return (torch.cat(xs).numpy(), torch.cat(ys).numpy(),
            torch.cat(us).numpy(), torch.cat(vs).numpy(), torch.cat(ps).numpy())


def plot_xpinn(nets, log10_K, n_per_domain=3000):
    x, y, u, v, p = evaluate_all_domains(nets, n_per_domain=n_per_domain)
    speed = np.sqrt(u ** 2 + v ** 2)
    K_now = 10.0 ** log10_K.item()

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

    sc0 = axes[0].scatter(x, y, c=speed, cmap="viridis", s=4)
    axes[0].set_ylabel("y (um)")
    axes[0].set_title(f"K = {K_now:.4e} cm^2   (K_gt = {K_GT_CM2:.4e} cm^2)")
    fig.colorbar(sc0, ax=axes[0]).set_label("speed (um/s)")

    sc1 = axes[1].scatter(x, y, c=p, cmap="coolwarm", s=4)
    axes[1].set_ylabel("y (um)")
    fig.colorbar(sc1, ax=axes[1]).set_label("pressure (mmHg)")

    step = max(1, len(x) // 800)
    axes[2].quiver(x[::step], y[::step], u[::step], v[::step], speed[::step],
                    cmap="viridis", scale_units="xy", angles="xy")
    axes[2].set_title("velocity direction")
    axes[2].set_xlabel("x (um)"); axes[2].set_ylabel("y (um)")

    fig.tight_layout()
    plt.show()


plot_xpinn(nets, log10_K)

# 9. Pressure gradient

def _hvpg_from_pressures(p3_mmhg, p4_mmhg):
    hvpg = p3_mmhg - p4_mmhg
    if hvpg < 5:
        interpretation = "normal range"
    elif hvpg < 10:
        interpretation = "mild / subclinical portal hypertension"
    elif hvpg < 12:
        interpretation = "clinically significant portal hypertension (CSPH)"
    else:
        interpretation = "high risk of variceal bleeding / decompensation"
    return hvpg, interpretation


def estimate_hvpg(nets, n_sample=3000, seed=7):
    generator = torch.Generator().manual_seed(seed)

    xyt3 = DOMAIN_SOURCES[3](n_sample, generator=generator)
    with torch.no_grad():
        _, _, p3 = nets[3](xyt3)
    whvp_mmhg = (p3.mean() / cfg.MMHG_TO_DYN_CM2).item()

    xyt4 = DOMAIN_SOURCES[4](n_sample, generator=generator)
    with torch.no_grad():
        _, _, p4 = nets[4](xyt4)
    fhvp_mmhg = (p4.mean() / cfg.MMHG_TO_DYN_CM2).item()

    hvpg, interpretation = _hvpg_from_pressures(whvp_mmhg, fhvp_mmhg)
    print(f"[XPINN]  WHVP proxy = {whvp_mmhg:.3f} mmHg   FHVP proxy = {fhvp_mmhg:.3f} mmHg   "
          f"HVPG = {hvpg:.3f} mmHg   -> {interpretation}")
    return hvpg, whvp_mmhg, fhvp_mmhg


def estimate_hvpg_from_cfd_ground_truth():
    p3_gt_pa = DATA["domains"]["sinusoid"]["p_gt"]
    p4_gt_pa = DATA["domains"]["central"]["p_gt"]
    whvp_mmhg = float(p3_gt_pa.mean()) * cfg.PA_TO_DYN_CM2 / cfg.MMHG_TO_DYN_CM2
    fhvp_mmhg = float(p4_gt_pa.mean()) * cfg.PA_TO_DYN_CM2 / cfg.MMHG_TO_DYN_CM2

    hvpg, interpretation = _hvpg_from_pressures(whvp_mmhg, fhvp_mmhg)
    print(f"[CFD]    WHVP proxy = {whvp_mmhg:.3f} mmHg   FHVP proxy = {fhvp_mmhg:.3f} mmHg   "
          f"HVPG = {hvpg:.3f} mmHg   -> {interpretation}")
    return hvpg, whvp_mmhg, fhvp_mmhg


def compare_hvpg_to_cfd(nets):
    hvpg_model, _, _ = estimate_hvpg(nets)
    hvpg_cfd, _, _ = estimate_hvpg_from_cfd_ground_truth()
    abs_err = abs(hvpg_model - hvpg_cfd)
    rel_err = abs_err / abs(hvpg_cfd) * 100.0 if hvpg_cfd != 0 else float("nan")
    print(f"|HVPG_model - HVPG_cfd| = {abs_err:.3f} mmHg   ({rel_err:.1f}% relative)")
    return hvpg_model, hvpg_cfd, abs_err


_ = compare_hvpg_to_cfd(nets)

# 9b. Permeability lookup table

# (upper_m2, lower_m2, label, relative_scale, feature), illustration only
K_DIAGNOSIS_TABLE = [
    (1e-11, 1e-12, "Healthy Liver Tissue", "1.0x (baseline)",
     "Open endothelial fenestrations; unhindered microvascular blood filtration."),
    (1e-12, 1e-13, "Mild-Moderate Fibrosis (F1-F2)", "~0.1x baseline",
     "Sinusoidal capillarization; initial collagen deposition in the Space of Disse."),
    (1e-13, 1e-15, "Severe Fibrosis / Cirrhosis (F3-F4)", "0.01-0.001x baseline",
     "Heavy fibrotic scar tissue formation; loss of fenestrations; high flow resistance."),
    (1e-14, 1e-16, "Hepatocellular Carcinoma (HCC)", "<0.001x baseline",
     "Dense desmoplastic tumor stroma; severe structural disorganization; elevated IFP."),
]


def diagnose_from_K(K_cm2):
    K_m2 = K_cm2 / cfg.M2_TO_CM2
    matches = [row for row in K_DIAGNOSIS_TABLE if row[1] <= K_m2 <= row[0]]

    print(f"Learned K = {K_cm2:.4e} cm^2 = {K_m2:.4e} m^2")
    if not matches:
        bound = "above the healthy-tissue range" if K_m2 > K_DIAGNOSIS_TABLE[0][0] else "below the HCC range"
        print(f"K is {bound} in this reference table, outside its scope. Interpret with caution.")
        return []

    for _, _, label, scale, feature in matches:
        print(f"  -> {label}  (relative permeability {scale})")
        print(f"     {feature}")

    if len(matches) > 1:
        print("Note: K falls in a band where reference ranges overlap, so permeability alone "
              "can't distinguish between these; real staging needs imaging/biopsy/biomarkers too.")

    print("Reference table only. This is a research heuristic and not a diagnostic tool.")
    return [label for _, _, label, _, _ in matches]


_ = diagnose_from_K(10.0 ** log10_K.item())

# 9c. Uncertainty on K

def estimate_k_uncertainty(nets, log10_K, n_evals=5, seed=1234):
    curvatures = []
    for i in range(n_evals):
        batch = sample_fixed_batch(cfg.LBFGS_N_COLL, cfg.LBFGS_N_INTERFACE,
                                    cfg.LBFGS_N_DATA, cfg.LBFGS_N_GAUGE, seed=seed + i)
        log10_K_local = log10_K.detach().clone().requires_grad_(True)
        loss, _ = total_loss(nets, log10_K_local, points=batch)
        grad1 = torch.autograd.grad(loss, log10_K_local, create_graph=True)[0]
        grad2 = torch.autograd.grad(grad1.sum(), log10_K_local)[0]
        curvatures.append(grad2.item())

    curvature = sum(curvatures) / len(curvatures)
    if curvature <= 0:
        print(f"Warning: average curvature {curvature:.3e} is non-positive, so log10_K may not be "
              "sitting cleanly at a local minimum. Uncertainty estimate unreliable; treat with caution.")
        return None

    std_log10_K = curvature ** -0.5
    print(f"log10(K) point estimate = {log10_K.item():.4f}   "
          f"approx. local std = {std_log10_K:.4f} (log10 units, from {n_evals} batches)")
    return std_log10_K


def diagnosis_probabilities(log10_K_mean, log10_K_std):
    def normal_cdf(x, mean, std):
        return 0.5 * (1.0 + math.erf((x - mean) / (std * math.sqrt(2.0))))

    probs = {}
    for upper_m2, lower_m2, label, scale, feature in K_DIAGNOSIS_TABLE:
        lo_cm2 = math.log10(lower_m2) + 4.0   # m^2 -> cm^2
        hi_cm2 = math.log10(upper_m2) + 4.0
        p = normal_cdf(hi_cm2, log10_K_mean, log10_K_std) - normal_cdf(lo_cm2, log10_K_mean, log10_K_std)
        probs[label] = max(p, 0.0)
    return probs


def diagnose_from_K_with_uncertainty(nets, log10_K, n_evals=5, seed=1234):
    K_point = 10.0 ** log10_K.item()
    print("Point-estimate diagnosis:")
    diagnose_from_K(K_point)
    print()

    std = estimate_k_uncertainty(nets, log10_K, n_evals=n_evals, seed=seed)
    if std is None:
        print("Skipping probabilistic breakdown. Uncertainty estimate unreliable (see warning above).")
        return None

    probs = diagnosis_probabilities(log10_K.item(), std)
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)

    print()
    print("Probabilistic breakdown (approximate relative confidence, and not a calibrated "
          "clinical probability; see markdown above):")
    for label, p in ranked:
        if p > 1e-6:
            print(f"  {label:38s} {p * 100:6.2f}%")

    primary_label, primary_p = ranked[0]
    plausible_but_unlikely = [(l, p) for l, p in ranked[1:] if p > 0.01]
    print()
    print(f"Primary diagnosis: {primary_label} ({primary_p * 100:.1f}% confidence)")
    if plausible_but_unlikely:
        others = ", ".join(f"{l} ({p * 100:.1f}%)" for l, p in plausible_but_unlikely)
        print(f"Plausible but less likely: {others}")
    else:
        print("No other category is plausible at this uncertainty level.")
    return probs


_ = diagnose_from_K_with_uncertainty(nets, log10_K)

# 10. Resume from a checkpoint

MORE_EPOCHS = 30000
RESUME_FROM = None     # None loads the newest checkpoint

if RESUME_FROM is None:
    _checkpoints = sorted(
        (f for f in os.listdir(cfg.CHECKPOINT_DIR) if f.endswith(".pt")),
        key=lambda f: os.path.getmtime(os.path.join(cfg.CHECKPOINT_DIR, f)),
    )
    if not _checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {cfg.CHECKPOINT_DIR}; run Section 7 first.")
    RESUME_FROM = os.path.join(cfg.CHECKPOINT_DIR, _checkpoints[-1])

nets, log10_K, hidden_width, start_epoch = load_checkpoint(RESUME_FROM)
print(f"resumed from {RESUME_FROM} at epoch {start_epoch}, "
      f"K = {10.0 ** log10_K.item():.6e} cm^2")

history_resumed = train_xpinn(nets, log10_K, epochs=MORE_EPOCHS, start_epoch=start_epoch)
_ = compare_hvpg_to_cfd(nets)
_ = diagnose_from_K_with_uncertainty(nets, log10_K)
plot_xpinn(nets, log10_K)

# 11. One validation run

CASE_NPZ_PATH = "hepatic_xpinn_dataset.npz"
RUN_SEED = 0
RESULTS_DIR = "/content/drive/MyDrive/xpinn_results"
RUN_ADAM_EPOCHS = cfg.epochs
RUN_LBFGS_MAX_ITER = cfg.LBFGS_MAX_ITER

os.makedirs(RESULTS_DIR, exist_ok=True)
torch.manual_seed(RUN_SEED)

load_case(CASE_NPZ_PATH)
nets, hidden_width = build_networks()
log10_K = torch.tensor([0.0], requires_grad=True, device=device)   # K starts at 1 cm^2

_ = train_xpinn(nets, log10_K, epochs=RUN_ADAM_EPOCHS, seed=RUN_SEED)
_ = train_xpinn_lbfgs(nets, log10_K, max_iter=RUN_LBFGS_MAX_ITER, start_epoch=RUN_ADAM_EPOCHS, seed=RUN_SEED)

hvpg_model, hvpg_cfd, hvpg_abs_err = compare_hvpg_to_cfd(nets)
K_point = 10.0 ** log10_K.item()

true_diagnosis = diagnose_from_K(K_GT_CM2)
pred_diagnosis = diagnose_from_K(K_point)
std_log10_K = estimate_k_uncertainty(nets, log10_K)

log10_K_gt = math.log10(K_GT_CM2)
log10_err = abs(log10_K.item() - log10_K_gt)
ci95_contains_truth = None
if std_log10_K is not None:
    ci95_contains_truth = bool(log10_err <= 1.96 * std_log10_K)

record = {
    "case_npz": CASE_NPZ_PATH,
    "seed": RUN_SEED,
    "adam_epochs": RUN_ADAM_EPOCHS,
    "lbfgs_max_iter": RUN_LBFGS_MAX_ITER,
    "K_gt_cm2": K_GT_CM2,
    "K_learned_cm2": K_point,
    "log10_K_gt": log10_K_gt,
    "log10_K_learned": log10_K.item(),
    "log10_error": log10_err,
    "std_log10_K": std_log10_K,
    "ci95_contains_truth": ci95_contains_truth,
    "hvpg_model_mmhg": hvpg_model,
    "hvpg_cfd_mmhg": hvpg_cfd,
    "hvpg_abs_error_mmhg": hvpg_abs_err,
    "true_diagnosis": true_diagnosis,
    "predicted_diagnosis": pred_diagnosis,
}

case_tag = os.path.splitext(os.path.basename(CASE_NPZ_PATH))[0]
record_path = os.path.join(RESULTS_DIR, f"{case_tag}_seed{RUN_SEED}.json")
with open(record_path, "w") as f:
    json.dump(record, f, indent=2)
print(f"saved result record -> {record_path}")
print(json.dumps(record, indent=2))

# 12. Collect the runs

import glob

import pandas as pd

record_paths = sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json")))
print(f"found {len(record_paths)} result records in {RESULTS_DIR}")

records = []
for p in record_paths:
    with open(p) as f:
        records.append(json.load(f))

df = pd.DataFrame(records)
df["case_tag"] = df["case_npz"].apply(lambda p: os.path.splitext(os.path.basename(p))[0])
df

summary = df.groupby("case_tag").agg(
    n_seeds=("seed", "count"),
    K_gt_cm2=("K_gt_cm2", "first"),
    log10_error_mean=("log10_error", "mean"),
    log10_error_std=("log10_error", "std"),
    hvpg_cfd_mmhg=("hvpg_cfd_mmhg", "first"),
    hvpg_model_mean=("hvpg_model_mmhg", "mean"),
    hvpg_model_std=("hvpg_model_mmhg", "std"),
    hvpg_abs_error_mean=("hvpg_abs_error_mmhg", "mean"),
    hvpg_abs_error_std=("hvpg_abs_error_mmhg", "std"),
).reset_index()
summary

def _primary_label(label_list):
    return label_list[0] if label_list else "Out of table range"

df["true_label"] = df["true_diagnosis"].apply(_primary_label)
df["pred_label"] = df["predicted_diagnosis"].apply(_primary_label)

_categories = [row[2] for row in K_DIAGNOSIS_TABLE]
if (df["true_label"] == "Out of table range").any() or (df["pred_label"] == "Out of table range").any():
    _categories = _categories + ["Out of table range"]

confusion = pd.crosstab(df["true_label"], df["pred_label"]).reindex(
    index=_categories, columns=_categories, fill_value=0
)
print(confusion)

accuracy = (df["true_label"] == df["pred_label"]).mean()
print(f"\nOverall diagnosis accuracy (primary-label match): {accuracy * 100:.1f}%  (n={len(df)})")

overlap_records = df[df["true_diagnosis"].apply(len) > 1]
if len(overlap_records) > 0:
    print(f"{len(overlap_records)} record(s) had a true K in a table overlap zone "
          "(ambiguous between two categories). See Section 9b.")

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

axes[0].scatter(df["K_gt_cm2"], df["K_learned_cm2"])
_lims_k = [min(df["K_gt_cm2"].min(), df["K_learned_cm2"].min()) * 0.5,
           max(df["K_gt_cm2"].max(), df["K_learned_cm2"].max()) * 2.0]
axes[0].plot(_lims_k, _lims_k, "k--", label="y = x")
axes[0].set_xscale("log"); axes[0].set_yscale("log")
axes[0].set_xlim(_lims_k); axes[0].set_ylim(_lims_k)
axes[0].set_xlabel("K_gt (cm^2)"); axes[0].set_ylabel("K_learned (cm^2)")
axes[0].set_title("Permeability: predicted vs. true"); axes[0].legend()

axes[1].scatter(df["hvpg_cfd_mmhg"], df["hvpg_model_mmhg"])
_lims_h = [0.0, max(df["hvpg_cfd_mmhg"].max(), df["hvpg_model_mmhg"].max()) * 1.2]
axes[1].plot(_lims_h, _lims_h, "k--", label="y = x")
axes[1].set_xlim(_lims_h); axes[1].set_ylim(_lims_h)
axes[1].set_xlabel("HVPG_cfd (mmHg)"); axes[1].set_ylabel("HVPG_model (mmHg)")
axes[1].set_title("HVPG: predicted vs. true"); axes[1].legend()

fig.tight_layout()
plt.show()

def bland_altman(true_vals, pred_vals, unit_label, ax=None):
    true_vals = np.asarray(true_vals, dtype=float)
    pred_vals = np.asarray(pred_vals, dtype=float)
    mean_vals = (true_vals + pred_vals) / 2.0
    diff_vals = pred_vals - true_vals
    bias = diff_vals.mean()
    sd = diff_vals.std(ddof=1)
    loa_lo, loa_hi = bias - 1.96 * sd, bias + 1.96 * sd

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(mean_vals, diff_vals)
    ax.axhline(bias, color="k", linestyle="-", label=f"bias = {bias:.3f}")
    ax.axhline(loa_hi, color="r", linestyle="--", label=f"+1.96 SD = {loa_hi:.3f}")
    ax.axhline(loa_lo, color="r", linestyle="--", label=f"-1.96 SD = {loa_lo:.3f}")
    ax.set_xlabel(f"mean of model & CFD ({unit_label})")
    ax.set_ylabel(f"model - CFD ({unit_label})")
    ax.set_title("Bland-Altman: HVPG_model vs HVPG_cfd")
    ax.legend()
    return bias, sd, loa_lo, loa_hi


bias, sd, loa_lo, loa_hi = bland_altman(df["hvpg_cfd_mmhg"], df["hvpg_model_mmhg"], "mmHg")
plt.tight_layout()
plt.show()
print(f"HVPG bias = {bias:.3f} mmHg   limits of agreement = [{loa_lo:.3f}, {loa_hi:.3f}] mmHg")

_has_ci = df["ci95_contains_truth"].notna()
if _has_ci.any():
    coverage = df.loc[_has_ci, "ci95_contains_truth"].mean()
    print(f"95% CI empirical coverage: {coverage * 100:.1f}% (nominal 95%), n={_has_ci.sum()}")
    if abs(coverage - 0.95) > 0.15:
        print("Coverage is far from nominal, so the Laplace approximation (Section 9c) is "
              "not well-calibrated here. Report this honestly; it is a real finding.")
else:
    print("No usable uncertainty estimates (all curvature evaluations were non-positive). "
          "cannot assess calibration.")

# Baseline CSV columns: case_tag, seed, hvpg_pred_mmhg and/or K_pred_cm2
BASELINE_RESULTS_PATH = "/content/drive/MyDrive/baseline_results.csv"

if os.path.exists(BASELINE_RESULTS_PATH):
    from scipy import stats

    baseline_df = pd.read_csv(BASELINE_RESULTS_PATH)
    merged = df.merge(baseline_df, on=["case_tag", "seed"], suffixes=("_xpinn", "_baseline"))

    xpinn_err = (merged["hvpg_model_mmhg"] - merged["hvpg_cfd_mmhg"]).abs()
    baseline_err = (merged["hvpg_pred_mmhg"] - merged["hvpg_cfd_mmhg"]).abs()

    t_stat, t_p = stats.ttest_rel(xpinn_err, baseline_err)
    w_stat, w_p = stats.wilcoxon(xpinn_err, baseline_err)

    print(f"n paired records: {len(merged)}")
    print(f"XPINN mean abs HVPG error:    {xpinn_err.mean():.3f} mmHg")
    print(f"Baseline mean abs HVPG error: {baseline_err.mean():.3f} mmHg")
    print(f"Paired t-test:         t={t_stat:.3f}, p={t_p:.4f}")
    print(f"Wilcoxon signed-rank:  W={w_stat:.3f}, p={w_p:.4f}")
else:
    print(f"No baseline results found at {BASELINE_RESULTS_PATH}. Export your baseline's "
          "per-case predictions to a CSV (see the comment above for the expected columns) "
          "to enable this comparison.")