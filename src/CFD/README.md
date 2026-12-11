# CFD

This folder generates the ground truth that the XPINN and the baselines are trained against. It meshes an idealized hepatic lobule, solves for blood flow through the lobule with FEniCSx, verifies the solution, and exports velocity and pressure at sampled points into the `.npz` datasets in `data/dataset/`.

Every geometric dimension, mesh tag, physical constant and sampling count is set in [`synthetic/config.py`](synthetic/config.py), and the other scripts read only from that file. Earlier versions of the geometry are kept in [`legacy/`](legacy), along with the reasons each version was replaced.

## The model

![The lobule geometry from above, with its dimensions](../../figures/hepatic_lobule_topdown.png)

The lobule is viewed from above. The portal vein, the hepatic artery and the central vein run along the axis of the lobule, perpendicular to the page, so they appear as round cross-sections. The terminal branches and the sinusoidal bed lie in the plane, and the point where the portal and arterial branches meet forms a Y-junction.

Because the trunks carry blood into and out of the plane, the domain has no inlet or outlet along its edges. Instead, flow enters and leaves through the trunk cross-sections as a volumetric source,

```
div u = -du_z/dz = s
```

which is what 3D incompressibility reduces to once it is projected onto the plane. The source `s` is constant within each trunk and is fixed by the prescribed flow rates. The branches and the sinusoidal bed have `s = 0`.

The vascular regions (portal vein, hepatic artery and central vein) follow the steady Navier–Stokes equations. The sinusoidal bed is modeled as a porous medium with the Brinkman equations, which add a drag term `(mu / k) u` to the momentum balance, where `k` is the permeability. The permeability is the only free parameter in the model, and is the quantity that the XPINN recovers.

The mesh has six mesh regions, which combine into the four XPINN regions. Each trunk is meshed separately from the branch it feeds, so that the source is confined to the trunks.

| XPINN region | Mesh regions | `div u` |
| --- | --- | --- |
| portal vein | 1 (branch), 5 (trunk) | `0`, `s_PV` |
| hepatic artery | 2 (branch), 6 (trunk) | `0`, `s_HA` |
| sinusoidal bed | 3 | `0` |
| central vein | 4 | `s_CV` |

The interfaces between XPINN regions carry facet tags 14 (portal vein and sinusoidal bed), 15 (hepatic artery and sinusoidal bed) and 16 (sinusoidal bed and central vein). Tags 17 and 18 mark the trunk chords, the lines where each trunk meets its branch, and the outer wall is tag 13.

## Running the pipeline

The pipeline is run from `synthetic/`, with the `fenicsx-env` environment active:

```bash
python run_pipeline.py                          # rebuilds the dataset
python run_pipeline.py --full                   # adds the mesh convergence and sensitivity studies
python run_pipeline.py --k 1.211767e-12         # reuses a known k and skips the calibration
python run_pipeline.py --only export validate   # reruns only the listed stages
python operating_points.py                      # writes the four datasets, grad03 to grad12
```

| Stage | Script | Output |
| --- | --- | --- |
| mesh | `lobule_gmsh.py` | `data/meshes/hepatic_lobule_multisurface.msh` |
| verify | `verify_brinkman_channel.py` | `validation/gate1_code_verification.json` |
| calibrate | `solve_flow.py --calibrate-k` | `validation/calibration.json` |
| collocation | `../collocation_points.py` | `data/collocation/` |
| export | `export.py` | `dataset/hepatic_xpinn_grad03.npz` |
| validate | `validate.py` | `validation/gate3_conservation.json` |
| convergence | `convergence.py` | `validation/gate2_mesh_convergence.json` |
| sensitivity | `sensitivity.py` | `validation/sensitivity.json` |
| report | `report.py` | `validation/VALIDATION_REPORT.md` |
| self-check | `../verify_dataset.py` | checks the finished dataset using numpy alone |

Additionally, `schematic.py` redraws the lobule figures from the tagged mesh, so that the figures always match the meshed geometry, and `lobule_gmsh.py --plot` draws the top-down view above.

Every figure is saved as a PDF and an SVG for the paper, and as a 300 dpi PNG. Dense point clouds and mesh fills are rasterized inside the vector files, since drawing 136k triangles as vector paths would greatly enlarge the files without any visible difference.

The pipeline runs single-threaded by default so that two runs produce identical labels. Each stage also records a hash of the geometry it ran against, and `report.py` marks a stage's results as stale, rather than reporting them, if the geometry has changed since that stage ran.

## The datasets

Each dataset is a single `.npz` file, loaded with `allow_pickle=True` because the point data is stored as nested dictionaries. `verify_dataset.py` reopens a finished dataset and checks everything described below using numpy alone, so the contents can be confirmed on a machine that cannot rerun the simulation.

At the top level:

| Key | Contents |
| --- | --- |
| `data` | the point data, split into `domains`, `interfaces`, `boundaries` and `sparse_observations` |
| `K_gt` | the permeability the labels were solved at (m²), which is the value the inverse problem should recover |
| `mu_pa_s`, `rho_kg_per_m3` | viscosity and density |
| `grad_div_gamma` | the solver's grad-div stabilization constant |
| `brinkman_drag_alpha_pa_s_per_m2` | `mu / k`, which applies only in the sinusoidal bed |
| `momentum_form`, `continuity_form` | the equations the labels solve, written out as strings |
| `source_terms_per_s` | the source `s` in each mesh region |
| `xpinn_subdomains` | which mesh regions make up each XPINN region |
| `diagnostics` | solver outputs such as region areas and prescribed versus recovered flow |
| `residual_floor` | how far the labels are from satisfying the equations exactly (see below) |
| `provenance` | hashes of the mesh and geometry, the dataset version and the git commit |

Every block of points under `domains`, `interfaces` and `boundaries` has the same fields:

| Field | Shape | Contents |
| --- | --- | --- |
| `xy` | (n, 2) | position, in micrometers |
| `u_gt` | (n, 2) | velocity, in m/s |
| `p_gt` | (n,) | pressure, in Pa, with the mean central-vein pressure set to zero |
| `source_per_s` | (n,) | the source `s` at that point |
| `mesh_tag` | (n,) | the mesh region the point was drawn from |
| `usable_for_pde_residual` | scalar | false for interface and trunk-chord points |
| `residual_floor_relative_median` | scalar | the block's residual floor |

Three details of this format are easy to overlook. First, an XPINN region is not necessarily source-free throughout, since the portal vein region includes both the branch (`s = 0`) and the trunk that feeds it, so a continuity loss that uses the true source has to read `source_per_s` point by point. Second, the source and mesh region are recorded at the moment each point is sampled, because recovering them afterwards from the position is ambiguous for points that lie exactly on a shared edge. Finally, points on interfaces and trunk chords lie exactly on element boundaries, where the derivatives of the solution jump, so these points are marked as unusable for the PDE residual, although they can still be used as data.

The XPINN enforces `div u = 0` everywhere rather than the true source. The two agree in the sinusoidal bed, where `k` is identified, and using the true source in the trunks made the recovered pressure gradient less accurate, because the network for each vascular region cannot easily represent a source that jumps from zero in the branch to a constant in the trunk (`src/experiments/source_term_test.py`).

The `sparse_observations` block holds 300 noisy observations taken from the sinusoidal bed, along with the clean values at the same points and the noise levels that were used. The XPINN in the paper does not use these observations. It instead uses the 90 vessel observations described in the top-level README, because vessel observations are closer to what could be measured in practice.

## The four operating points

`operating_points.py` writes a dataset for each of four target gradients. All four datasets share one mesh and one set of sampled points, so the only difference between them is `k`.

| Dataset | Target (mmHg) | Achieved (mmHg) | `k` (m²) | Mean bed speed (µm/s) |
| --- | --- | --- | --- | --- |
| `grad03` | 3 | 3.009 | 1.2118e-12 | 416.0 |
| `grad06` | 6 | 6.007 | 5.9008e-13 | 416.0 |
| `grad10` | 10 | 10.005 | 3.4915e-13 | 416.0 |
| `grad12` | 12 | 12.004 | 2.8976e-13 | 416.0 |

The mean bed speed is the same in every dataset because the inflow is prescribed. Lowering `k` raises the resistance of the sinusoidal bed, so the same flow requires a larger pressure gradient, but the velocity field does not change. All of the information about `k` is therefore contained in the pressure, and consequently an inverse problem that observes only velocity cannot identify `k`. We verified this directly: across a sweep that changes the gradient 17-fold, the mean bed speed changes by only 3 parts in 10,000 (`sweep_permeability.py`).

The datasets deliberately stop at 12 mmHg. The inflow is fixed, so the gradient grows as `1/k` without limit, reaching 336 mmHg at `k = 1e-14` m². Beyond 12 mmHg, the healthy-lobule geometry is no longer a reasonable representation of a cirrhotic liver, where nodules, scarring and shunting change the architecture itself, and the mesh can no longer resolve the thin boundary layer at the sinusoid walls, which has a width of about `sqrt(k)`.

## How the calibrated permeability compares to published values

Published Darcy permeabilities for healthy liver tissue span about two orders of magnitude, depending on how they were measured. `config.K_LITERATURE` lists these values, and `config.permeability_context(k)` reports where a given `k` falls within that range.

| Source | `k` (m²) | Method |
| --- | --- | --- |
| Coombe et al. (2022), sinusoid | 1.125e-12 | homogenized dual-continuum model |
| Coombe et al. (2022), tissue | 6.9e-14 to 1.23e-12 | the same model, under different assumed porosities |
| Debbaut et al. (2012) | 1.56e-14 to 3.64e-14 | corrosion cast and micro-CT of a healthy human liver |
| this model | 1.2118e-12 | calibrated to a 3 mmHg gradient in a 2D homogenized bed |

The calibrated value agrees with the dual-continuum model to within 8%, but is 35 to 75 times higher than the corrosion-cast measurements. Whether a homogenized 2D bed and a cast 3D network describe the same quantity is an open question, so we report the disagreement.

We also do not map permeability to a fibrosis stage (which would be a natural extension of the work). The four Coombe values come from a single paper on one kind of tissue and still differ 18-fold depending on the assumed porosity, and a cirrhotic liver (Peeters et al., 2015) was measured to have a higher local permeability than healthy liver, because dilated sinusoids and shunts lower the resistance between nodules. The gradient, in contrast, can be compared against clinical thresholds, and that comparison is the only clinical classification the model makes (`config.clinical_state`).

## Calibration

Only the permeability is calibrated, against the portal-to-central gradient. The shape of the sinusoidal bed follows from the span of the branches where the bed begins and the opening into the central vein where the bed ends, both of which are fixed by measured vessel sizes. The mean bed speed is therefore an output of the model, and it is 416 µm/s, inside the 407–451 µm/s range measured in human sinusoids.

However, the mean bed speed is simply the prescribed flow divided by the cross-section of the sinusoidal bed, and that cross-section depends on `WALL_FILLET_R`, a small fillet added to the sharp corner where the bed meets the central vein so that the mesh would converge. A larger fillet narrows the opening and increases the mean bed speed:

| `WALL_FILLET_R` (µm) | Mean bed speed (µm/s) | Gradient (mmHg) |
| --- | --- | --- |
| 0 (sharp corner) | 397.6 | 2.781 |
| 1.0 | 406.6 | 2.889 |
| 2.0 (used) | 416.0 | 3.009 |
| 3.0 | 425.8 | 3.143 |

The fillet radius was not chosen to place the mean bed speed inside the measured range, but a different, equally reasonable radius would have placed it just outside, so we treat the agreement as a sanity check on the geometry rather than as external validation that the model is correct.

We also avoid calling the gradient "HVPG". The clinical hepatic venous pressure gradient is measured with a catheter wedged into a hepatic vein, far downstream of any single lobule, so a lobule-scale model can only estimate the sinusoidal pressure gradient that HVPG is meant to reflect.

## Verification and validation

`report.py` gathers the results of every check into [`VALIDATION_REPORT.md`](../../data/validation/VALIDATION_REPORT.md), following the ASME V&V 20 and V&V 40 standards.

The first check verifies the solver itself. Brinkman flow through a straight channel has a closed-form solution, which reduces to ordinary Poiseuille flow as `k` grows, so one benchmark covers both regimes. The solver converges at order 2.92 against this solution, close to the theoretical rate of 3.

The second check is mesh convergence. The lobule is solved on four successively refined meshes, and Richardson extrapolation and the grid convergence index (GCI) estimate the remaining discretization error. On the finest meshes, the GCI of the calibrated gradient is 0.0004%.

The third group of checks covers conservation, the boundary conditions and the interfaces. All 24 of these checks pass, with the prescribed flows recovered to about 1e-7 and velocity continuous across every interface.

The last group of checks confirms that the model is physiologically reasonable. Every dimension falls inside its published range, and the mean bed speed and the gradient sit inside their measured ranges. These checks show that the benchmark is realistic, but since both the gradient and the mean bed speed are tied to inputs (see above), they are not independent evidence that the model is correct.

## Known limitations

A single effective `k` is self-consistent for this inverse problem, since the XPINN recovers the same `k` the labels were solved with, but it is a simplification of the real tissue.

The flow in the arterial branch is slower than in the portal branch. Both branches are given the same diameter, within the measured 15–35 µm range, so the 75/25 split in flow carries over directly into their speeds.

Projecting 3D flow onto the plane gives `div u = s` exactly, but the in-plane momentum equation would also gain terms involving the out-of-plane velocity, and these terms are omitted.

At a Reynolds number of about 3e-6, the convective term is roughly 3e-5 of the largest term, so the flow is effectively Stokes flow. We still solve the full nonlinear equations so that the verification exercises the same code that produces the labels.

Finally, the flow is steady, blood is treated as Newtonian, the vessel walls are rigid and only one lobule is modeled. The model therefore omits pulsatile flow, the change in blood viscosity in small vessels, the flexing of the vessel walls and any interaction with neighboring lobules.
