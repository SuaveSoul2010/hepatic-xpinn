# Retrains the XPINN with the domain boundaries moved, or with loss terms switched off

import argparse, json, math, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ablation"))
import _harness
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
MM = 1.0 / 1333.22
X_IN, X_OUT = 50.0, 312.0          # bed boundaries (um)
N_IFACE_POOL = 500                 # same size as the dataset's interface sets


def fluid_segments(wall_xy, xc, band=1.5, gap=1.0):
    ys = np.sort(wall_xy[np.abs(wall_xy[:, 0] - xc) < band][:, 1])
    assert len(ys) >= 2, f"no wall points near x = {xc}"
    clusters, cur = [], [ys[0]]
    for y in ys[1:]:
        if y - cur[-1] > gap:
            clusters.append(float(np.mean(cur))); cur = [y]
        else:
            cur.append(y)
    clusters.append(float(np.mean(cur)))
    assert len(clusters) % 2 == 0, f"odd wall crossings at x = {xc}: {clusters}"
    return [(clusters[i], clusters[i + 1]) for i in range(0, len(clusters), 2)]


def line_pool(segments, n, rng, x=None, y=None):
    lens = np.array([b - a for a, b in segments])
    which = rng.choice(len(segments), size=n, p=lens / lens.sum())
    t = rng.uniform(size=n)
    s = np.array([segments[i][0] + t[j] * lens[i] for j, i in enumerate(which)])
    if x is not None:
        return np.stack([np.full(n, x), s], axis=1)
    return np.stack([s, np.full(n, y)], axis=1)


class Partition:

    def __init__(self, kind, delta=0.0, cuts=None, wall_xy=None, x_range=None):
        self.kind, self.delta = kind, float(delta)
        rng = np.random.default_rng(0)
        if kind == "shift":
            self.x_in, self.x_out = X_IN + self.delta, X_OUT - self.delta
            self.interfaces = []                    # [(name, a, b, xy_um)]; empty for delta 0
            if self.delta > 0:
                for xc in (self.x_in, self.x_out):
                    assert X_IN + 3 < xc < X_OUT - 3, "shifted cut must lie inside the bed"
                seg = fluid_segments(wall_xy, self.x_in)
                assert len(seg) == 1
                lo, hi = seg[0]
                self.interfaces = [
                    ("I_1_3", 1, 3, line_pool([(lo, 0.0)], N_IFACE_POOL, rng, x=self.x_in)),
                    ("I_2_3", 2, 3, line_pool([(0.0, hi)], N_IFACE_POOL, rng, x=self.x_in)),
                    ("I_1_2", 1, 2, line_pool([(X_IN, self.x_in)], N_IFACE_POOL, rng, y=0.0)),
                    ("I_3_4", 3, 4, line_pool(fluid_segments(wall_xy, self.x_out), N_IFACE_POOL, rng,
                                              x=self.x_out)),
                ]
            self.cuts = [self.x_in, self.x_out]
        elif kind == "strips":
            if cuts is None:
                lo, hi = x_range
                cuts = [lo + k * (hi - lo) / 4 for k in (1, 2, 3)]
            self.cuts = sorted(float(c) for c in cuts)
            assert len(self.cuts) == 3
            for c in self.cuts:
                assert min(abs(c - X_IN), abs(c - X_OUT)) > 3, "cut too close to a physical boundary"
            self.interfaces = [
                (f"I_{k + 1}_{k + 2}", k + 1, k + 2,
                 line_pool(fluid_segments(wall_xy, c), N_IFACE_POOL, rng, x=c))
                for k, c in enumerate(self.cuts)]
        else:
            raise ValueError(kind)

    def cell_of(self, xy_um):
        x, y = xy_um[:, 0], xy_um[:, 1]
        if self.kind == "shift":
            # inclusive, since the trunk points end at x = 50 and the bed points at 312
            c = np.where(x <= self.x_in, np.where(y < 0, 1, 2), np.where(x <= self.x_out, 3, 4))
        else:
            c = 1 + np.searchsorted(np.array(self.cuts), x, side="right")
        return c.astype(np.int64)

    def tag(self):
        if self.kind == "shift":
            return f"shift{self.delta:g}"
        return "strips_" + "_".join(f"{c:.0f}" for c in self.cuts)


class Partitioned:

    def __init__(self, ns, part, seed):
        self.ns, self.part = ns, part
        cfg, dev = ns["cfg"], ns["device"]
        self.cfg, self.dev = cfg, dev
        self.um = 1.0 / cfg.UM_TO_CM
        identity = part.kind == "shift" and part.delta == 0

        # collocation pools per cell, each point tagged with its physical domain
        self.pool_xyt, self.pool_phys = {}, {}
        if identity:                       # the XPINN's own pools, same order
            for d in (1, 2, 3, 4):
                xyt = ns["DOMAIN_SOURCES"][d].xyt
                assert (self.cells(xyt) == d).all(), f"delta 0 misroutes domain {d}"
                self.pool_xyt[d] = xyt
                self.pool_phys[d] = torch.full((xyt.shape[0],), d, dtype=torch.long, device=dev)
        else:
            allx = torch.cat([ns["DOMAIN_SOURCES"][d].xyt for d in (1, 2, 3, 4)])
            allp = torch.cat([torch.full((ns["DOMAIN_SOURCES"][d].xyt.shape[0],), d, dtype=torch.long)
                              for d in (1, 2, 3, 4)]).to(dev)
            cells = torch.as_tensor(self.cells(allx), device=dev)
            for c in (1, 2, 3, 4):
                m = cells == c
                assert int(m.sum()) > 0, f"empty cell {c}"
                self.pool_xyt[c], self.pool_phys[c] = allx[m], allp[m]
        # a cell needs the fused residual only if it holds both bed and vessel points
        self.mixed = {c: bool((self.pool_phys[c] == 3).any() and (self.pool_phys[c] != 3).any())
                      for c in (1, 2, 3, 4)}

        # interfaces: the XPINN's own for the identity partition, else the cuts
        if identity:
            self.interfaces = [(n, a, b, s) for n, a, b, s in ns["INTERFACE_SOURCES"]]
        else:
            self.interfaces = []
            for n, a, b, xy_um in part.interfaces:
                self.interfaces.append((n, a, b, ns["PointCloud"](ns["_xy_um_to_xyt_cm"](xy_um))))

        # one network per cell, normalized to the cell's bounding box
        width = ns["find_width_for_budget"]()
        torch.manual_seed(seed)
        self.nets = {}
        for c in (1, 2, 3, 4):
            xyt = self.pool_xyt[c]
            b = {"x": (float(xyt[:, 0].min()), float(xyt[:, 0].max())),
                 "y": (float(xyt[:, 1].min()), float(xyt[:, 1].max())), "t": (0.0, 0.0)}
            if identity:
                b = ns["DOMAIN_BOUNDS_CM"][c]
            self.nets[c] = ns["DomainMLP"](b, width, u_scale=cfg.U_REF_CM_S,
                                           p_scale=cfg.P_REF_DYN_CM2).to(dev)
        self.width = width
        self.log10_K = torch.tensor([0.0], requires_grad=True, device=dev)

    def cells(self, xyt):
        return self.part.cell_of(xyt[:, :2].detach().cpu().numpy() * self.um)

    def forward(self, xyt):
        cells = self.cells(xyt)
        uniq = np.unique(cells)
        if len(uniq) == 1:
            return self.nets[int(uniq[0])](xyt)
        out = torch.zeros(xyt.shape[0], 3, device=self.dev)
        for c in uniq:
            idx = torch.as_tensor(np.nonzero(cells == c)[0], device=self.dev)
            u, v, p = self.nets[int(c)](xyt[idx])
            out = out.index_put((idx,), torch.cat([u, v, p], dim=1))
        return out[:, 0:1], out[:, 1:2], out[:, 2:3]

    # same loss terms, weights and sampling order as the XPINN
    @staticmethod
    def _sample(n_avail, n, gen):
        if n >= n_avail:
            return None
        return torch.randint(0, n_avail, (n,), generator=gen)

    def loss(self, gen):
        ns, cfg = self.ns, self.cfg
        K = torch.pow(10.0, self.log10_K)
        l_pde = 0.0
        for c in (1, 2, 3, 4):
            idx = self._sample(self.pool_xyt[c].shape[0], cfg.N_COLLOCATION, gen)
            xyt = self.pool_xyt[c] if idx is None else self.pool_xyt[c][idx]
            phys = self.pool_phys[c] if idx is None else self.pool_phys[c][idx.to(self.dev)]
            if self.mixed[c]:
                fm, fx, fy = mixed_residual(ns, self.nets[c], xyt, (phys == 3).unsqueeze(1), K, cfg)
            else:                          # single-physics cell: the original residual
                did = int(self.pool_phys[c][0])
                fm, fx, fy = ns["pde_residual"](did, self.nets[c], xyt, cfg.RHO, cfg.MU, K=K,
                                                grad_div_gamma=cfg.GRAD_DIV_GAMMA)
            l_pde = l_pde + ((fm / cfg.MASS_RESIDUAL_SCALE).pow(2)
                             + (fx / cfg.MOMENTUM_RESIDUAL_SCALE).pow(2)
                             + (fy / cfg.MOMENTUM_RESIDUAL_SCALE).pow(2)).mean()

        l_int = 0.0
        for _, a, b, sampler in self.interfaces:
            xyt = sampler(cfg.N_INTERFACE, generator=gen)
            ua, va, pa = self.nets[a](xyt)
            ub, vb, pb = self.nets[b](xyt)
            l_int = l_int + (((ua - ub) / cfg.U_REF_CM_S).pow(2).mean()
                             + ((va - vb) / cfg.U_REF_CM_S).pow(2).mean()
                             + ((pa - pb) / cfg.P_REF_DYN_CM2).pow(2).mean())

        l_data = 0.0
        for _, _, sampler in ns["SPARSE_DATA_SOURCES"]:
            xyt, uvp = sampler(cfg.N_DATA, generator=gen)
            u, v, p = self.forward(xyt)
            mu_, mv_, mp_ = sampler.component_mask
            terms = []
            if mu_:
                terms.append(((u - uvp[:, 0:1]) / cfg.U_REF_CM_S).pow(2).mean())
            if mv_:
                terms.append(((v - uvp[:, 1:2]) / cfg.U_REF_CM_S).pow(2).mean())
            if mp_:
                terms.append(((p - uvp[:, 2:3]) / cfg.P_REF_DYN_CM2).pow(2).mean())
            l_data = l_data + sum(terms)

        xyt = ns["DOMAIN_SOURCES"][4](cfg.N_GAUGE, generator=gen)
        _, _, p = self.forward(xyt)
        l_gauge = (p.mean() / cfg.P_REF_DYN_CM2).pow(2)

        total = (cfg.LAMBDA_PDE * l_pde + cfg.LAMBDA_INTERFACE * l_int + cfg.LAMBDA_DATA * l_data
                 + cfg.LAMBDA_GAUGE * l_gauge + cfg.LAMBDA_K_PRIOR * ns["k_prior_loss"](self.log10_K))
        return total, dict(pde=float(l_pde), interface=float(l_int), data=float(l_data),
                           gauge=float(l_gauge))

    def train_segment(self, steps, seed, start, log_every):
        cfg = self.cfg
        gen = torch.Generator().manual_seed(seed)
        params = []
        for net in self.nets.values():
            params += list(net.parameters())
        opt = torch.optim.Adam([{"params": params, "lr": cfg.ADAM_LR},
                                {"params": [self.log10_K], "lr": cfg.K_LR}])
        t0 = time.time()
        for step in range(1, steps + 1):
            opt.zero_grad()
            loss, br = self.loss(gen)
            loss.backward()
            opt.step()
            if step % log_every == 0 or step == 1:
                print(f"[epoch {start + step:6d}] loss={loss.item():.4e} pde={br['pde']:.3e} "
                      f"int={br['interface']:.3e} data={br['data']:.3e} "
                      f"k/k_gt={10 ** self.log10_K.item() / self.ns['K_GT_CM2']:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)

    @torch.no_grad()
    def metrics(self, scpg_ref):
        ds = self.ns["DOMAIN_SOURCES"]
        p3 = self.forward(ds[3].xyt)[2].mean().item()
        p4 = self.forward(ds[4].xyt)[2].mean().item()
        scpg = (p3 - p4) * MM
        k_cm2 = 10.0 ** self.log10_K.item()
        return dict(K_m2=k_cm2 / self.cfg.M2_TO_CM2, K_ratio_to_gt=k_cm2 / self.ns["K_GT_CM2"],
                    scpg_mmhg=scpg, scpg_reference_mmhg=scpg_ref,
                    scpg_rel_err=abs(scpg - scpg_ref) / abs(scpg_ref))

    def save(self, path, epoch):
        torch.save({"epoch": epoch, "hidden_width": self.width,
                    "log10_K": self.log10_K.detach().clone(),
                    **{f"net{c}": n.state_dict() for c, n in self.nets.items()}}, path)


def mixed_residual(ns, net, xyt, bed, K, cfg):
    g, rho, mu = cfg.GRAD_DIV_GAMMA, cfg.RHO, cfg.MU
    _grad = ns["_grad"]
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
    adv_x = torch.where(bed, (mu / K) * u, rho * (u * u_x + v * u_y))
    adv_y = torch.where(bed, (mu / K) * v, rho * (u * v_x + v * v_y))
    f_x = adv_x + p_x - mu * (u_xx + u_yy) - g * mu * (u_xx + v_yx)
    f_y = adv_y + p_y - mu * (v_xx + v_yy) - g * mu * (u_xy + v_yy)
    return f_mass, f_x, f_y


def scpg_reference(npz):
    d = np.load(npz, allow_pickle=True)["data"].item()["domains"]
    return (float(np.asarray(d["sinusoid"]["p_gt"]).mean())
            - float(np.asarray(d["central"]["p_gt"]).mean())) * 10.0 * MM


def make_partition(args, ns):
    wall = np.asarray(ns["DATA"]["boundaries"]["wall"]["xy"])
    allx = np.concatenate([np.asarray(ns["DATA"]["domains"][n]["xy"])[:, 0]
                           for n in ("artery", "portal", "sinusoid", "central")])
    return Partition(args.partition, delta=args.delta, cuts=args.cuts, wall_xy=wall,
                     x_range=(float(allx.min()), float(allx.max())))


def check_identity(args):
    npz = ROOT / "data" / "dataset" / f"hepatic_xpinn_{args.points[0]}.npz"
    seed, segs = args.seeds[0], [30, 20]
    ns = _harness.load(str(npz))
    ns["cfg"].CHECKPOINT_DIR = str(OUT / "checkpoints" / "_decomp_check")
    torch.manual_seed(seed)
    nets, _ = ns["build_networks"]()
    lk = torch.tensor([0.0], requires_grad=True, device=ns["device"])
    start = 0
    for s in segs:
        ns["train_xpinn"](nets, lk, epochs=s, seed=seed, log_every=10 ** 9, start_epoch=start)
        start += s

    ns2 = _harness.load(str(npz))
    args.partition, args.delta = "shift", 0.0
    m = Partitioned(ns2, make_partition(args, ns2), seed)
    start = 0
    for s in segs:
        m.train_segment(s, seed, start, 10 ** 9)
        start += s
    dk = abs(lk.item() - m.log10_K.item())
    dw = max((a - b).abs().max().item() for d in (1, 2, 3, 4)
             for a, b in zip(nets[d].parameters(), m.nets[d].parameters()))
    print(f"identity check after {sum(segs)} steps: |d log10 k| = {dk:.3e}, max |d weight| = {dw:.3e}")

    # the fused residual must equal the originals on each physics
    cfg, K = ns2["cfg"], torch.pow(10.0, torch.tensor([-7.9], device=ns2["device"]))
    worst = 0.0
    for did, flag in ((1, False), (2, False), (4, False), (3, True)):
        xyt = ns2["DOMAIN_SOURCES"][did].xyt[:500]
        ref = ns2["pde_residual"](did, m.nets[1], xyt, cfg.RHO, cfg.MU, K=K, grad_div_gamma=cfg.GRAD_DIV_GAMMA)
        bed = torch.full((xyt.shape[0], 1), flag, device=ns2["device"])
        got = mixed_residual(ns2, m.nets[1], xyt, bed, K, cfg)
        for a, b in zip(ref, got):
            worst = max(worst, ((a - b).abs().max() / a.abs().max().clamp_min(1e-30)).item())
    print(f"fused residual vs originals: max relative difference {worst:.3e}")
    return dk, max(dw, worst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partition", choices=["shift", "strips"], default="shift")
    ap.add_argument("--delta", type=float, default=0.0, help="shift: cut displacement into the bed (um)")
    ap.add_argument("--cuts", type=float, nargs=3, default=None, help="strips: cut positions (um)")
    ap.add_argument("--points", nargs="+", default=["grad03", "grad10"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--segments", nargs="+", type=int, default=[25000, 25000, 50000])
    ap.add_argument("--log-every", type=int, default=5000)
    ap.add_argument("--check", action="store_true", help="verify delta = 0 reproduces the XPINN, then exit")
    ap.add_argument("--describe", action="store_true", help="print the partition and exit")
    ap.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE",
                    help="override cfg loss weights, e.g. LAMBDA_GAUGE=0 (needs --label)")
    ap.add_argument("--label", default=None, help="tag suffix for --set runs, e.g. nogauge")
    args = ap.parse_args()
    overrides = {}
    for kv in args.set:
        name, val = kv.split("=")
        if not name.startswith("LAMBDA_"):
            ap.error(f"--set only takes loss weights (LAMBDA_*), got {name}")
        overrides[name] = float(val)
    if overrides and not args.label:
        ap.error("--set needs --label")

    if args.check:
        dk, dw = check_identity(args)
        # GPU kernels aren't deterministic, so allow ~1e-7 drift in the weights
        sys.exit(0 if dk == 0 and dw < 1e-5 else 1)

    for pt in args.points:
        npz = ROOT / "data" / "dataset" / f"hepatic_xpinn_{pt}.npz"
        ref = scpg_reference(npz)
        for sd in args.seeds:
            ns = _harness.load(str(npz))
            for name, val in overrides.items():
                assert hasattr(ns["cfg"], name), name
                setattr(ns["cfg"], name, val)
            part = make_partition(args, ns)
            label = f"_{args.label}" if args.label else ""
            tag = f"decomp_{part.tag()}{label}_{pt}_s{sd}"
            jf = OUT / f"{tag}.json"
            m = Partitioned(ns, part, sd)
            info = dict(partition=part.kind, delta_um=part.delta, cuts_um=part.cuts,
                        interfaces=[n for n, *_ in m.interfaces] or [n for n, *_ in ns["INTERFACE_SOURCES"]],
                        pool_sizes={c: int(m.pool_xyt[c].shape[0]) for c in (1, 2, 3, 4)},
                        bed_points_per_cell={c: int((m.pool_phys[c] == 3).sum()) for c in (1, 2, 3, 4)},
                        hidden_width=m.width, segments=args.segments,
                        lambda_int=ns["cfg"].LAMBDA_INTERFACE, overrides=overrides)
            if args.describe:
                print(json.dumps(info, indent=1)); break
            if jf.exists():
                print(f"skip {tag} (exists)", flush=True); continue
            ck = OUT / "checkpoints" / tag
            ck.mkdir(parents=True, exist_ok=True)
            print(f"\n=== {tag} ===\n{json.dumps(info)}", flush=True)
            probes, start, t0 = [], 0, time.time()
            for s in args.segments:
                m.train_segment(s, sd, start, args.log_every)
                start += s
                m.save(ck / f"epoch{start}.pt", start)
                probes.append(dict(epoch=start, **m.metrics(ref)))
                print(f"  -> epoch {start}: k/k_gt={probes[-1]['K_ratio_to_gt']:.4f} "
                      f"SCPG err={100 * probes[-1]['scpg_rel_err']:.2f}%", flush=True)
            row = dict(point=pt, seed=sd, epochs=start, **info, **probes[-1], probes=probes,
                       wall_time_s=time.time() - t0)
            jf.write_text(json.dumps(row, indent=2))
        if args.describe:
            continue


if __name__ == "__main__":
    main()
