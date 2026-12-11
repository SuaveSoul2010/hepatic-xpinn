# xiang-aajh

This is the code and data behind our work on inverse modeling of blood flow in the hepatic lobule, the small hexagonal unit the liver is built from. Blood enters a lobule through the portal vein and hepatic artery, filters through a dense network of capillaries called sinusoids, and drains into the central vein. As the liver scars, that sinusoidal network becomes harder to push blood through, and the pressure needed to drive the same flow goes up. Measuring this pressure directly in a patient is invasive (requiring transjugular catheterization), so we wanted to determine how accurately it could be recovered from a small number of synthetic measurements.

The project has two halves. The first is a CFD finite-element simulation of flow through an idealized lobule, which acts as the ground truth. The second is the extended physics-informed neural network (XPINN) that is shown only 90 sparse observations from that simulation and that recovers two quantities: the permeability `k` of the sinusoidal bed, and the sinusoid-to-central-vein pressure gradient (SCPG), a lobule-scale analogue for the clinical hepatic venous pressure gradient (HVPG).

![The simulated part of the lobule, viewed from above, with the portal and arterial branches on the left, the sinusoidal bed in the middle and the central vein on the right](figures/hepatic_lobule_circulation.png)

## The model

We look at the lobule from above. The portal vein, hepatic artery and central vein run perpendicular to this plane, so they appear as round cross-sections, while the branches feeding the sinusoids and the sinusoidal bed itself lie in the plane. Since blood enters and leaves through those cross-sections rather than through an edge of the domain, the inflow and outflow appear as a volumetric source in the trunks. The vascular regions (portal vein, hepatic artery, and central vein) follow the Navier–Stokes equations, and the sinusoidal bed is modeled as a porous Brinkman medium whose permeability `k` is the parameter we calibrate in the CFD.

That calibration targets a portal-to-central pressure gradient. We built four datasets, each fitted to a different gradient, running from a healthy liver up to the range where bleeding from varices becomes a risk.

| Dataset | Target gradient (mmHg) | `k` (m²) | Clinical meaning of the gradient |
| --- | --- | --- | --- |
| `grad03` | 3 | 1.21e-12 | normal |
| `grad06` | 6 | 5.90e-13 | elevated |
| `grad10` | 10 | 3.49e-13 | clinically significant portal hypertension |
| `grad12` | 12 | 2.90e-13 | risk of variceal bleeding |

Only `k` (and consequently the pressure) changes between the four datasets, so the velocity field is the same in all of them. This turns out to matter a great deal for the inverse problem (more on that below). The finished datasets are in [`data/dataset/`](data/dataset).

More on the simulation, and how it was verified, in [`src/CFD/`](src/CFD).

## The XPINN

The XPINN splits the lobule into four regions along the lobule anatomy (hepatic artery, portal vein, sinusoidal bed and central vein) and gives each region its own small network. Each network is trained on the equations that hold in its region, and an interface loss ties neighboring networks together so that velocity and pressure stay continuous across the boundaries. The permeability is a single trainable number, `log10 k`, that only appears in the sinusoidal bed's equations. Together the four networks have 34,540 parameters.

![The four regions and where the 90 observations sit, the four networks plus the trainable log10 k, and the five loss terms that make up the training loss](figures/xpinn_schematic.png)

The figure above shows how this fits together. The interface loss only asks that u, v and p match where two regions meet, and the gauge loss pins the mean central-vein pressure to zero, since the equations only see pressure through its gradient. The k prior is a soft penalty that only kicks in if `log10 k` wanders outside a broad physiological range. The diagram is drawn in TikZ, and [`figures/xpinn_schematic.tex`](figures/xpinn_schematic.tex) rebuilds it with `pdflatex`.

The 90 observations comprise 20 points at each inlet with velocity and pressure, and 50 velocity-only points in the central vein, roughly what a Doppler ultrasound would measure there. Every run starts from `k = 1 cm²`, about eight orders of magnitude above the true value, and trains for 100,000 Adam steps in three stretches (25k, 25k and 50k), restarting the optimizer and resampling collocation points between them.

We compare against two baselines that receive exactly the same 90 observations. The first baseline is a single physics-informed network over the whole lobule (the "vanilla PINN," 35,313 parameters), which is given the same equations, loss weights and training budget as the XPINN, but has no notion of regions. The second is a plain neural network fit to the observations with no physics at all, which can predict pressure but has no way to estimate `k`.

## Results

Over four datasets and four random seeds (16 runs per method):

| Method | `k` error (%) | SCPG error (%) |
| --- | --- | --- |
| XPINN | 7.7 ± 5.3 | 2.77 ± 1.35 |
| Vanilla PINN | 116.5 ± 10.5 | 1.19 ± 0.56 |
| Data-only network | — | 27.29 ± 7.76 |

The XPINN recovers `k` to within about 8%, while the single network overestimates it by roughly a factor of two in every run. The vanilla PINN does get a slightly better pressure gradient, but this comes from the observed pressures and the central-vein reference pinning both ends of the pressure field rather than from the physics being right. If the permeability it recovers is forward fed into the simulation, the gradient it predicts is off by about 52%, compared with about 7% for the XPINN.

![k error and SCPG error against training step for the three methods](figures/results/convergence.png)

The improvement comes from lining the network boundaries up with the physical ones, not just from having four networks. When we keep the four networks but move the boundaries between them (away from the anatomical interface), either shifting them into the sinusoidal bed or replacing them with equal-width strips, the `k` error climbs to between 60% and 94%.

![The three partitions we compared: the physical one, shifted cuts and equal-width strips](figures/results/partition_ablation.png)

The other finding is that `k` can only be identified when pressure is measured. Velocity observations by themselves only pin down the product of `k` and the pressure gradient, so with velocity data alone, the recovered `k` drifts anywhere from 53 to 234 times the true value. Pressure at both inlets gives the best recovery, and pressure at only one of them still works, though less accurately.

## Setting up

The simulation side requires FEniCSx, which is much easier to install from conda-forge than with pip, so everything is run in one conda environment. PyTorch is not part of the environment file because the right build depends on the GPU, so it gets installed afterwards (we used PyTorch 2.13 with CUDA 13).

```bash
conda env create -f environment.yml
conda activate fenicsx-env
pip install torch
```

The datasets are already in the repository, so it is possible to skip the simulation entirely and go straight to training.

## Rebuilding the datasets

The whole simulation pipeline runs from one script. It builds the mesh, verifies the solver against an analytic solution, calibrates `k`, samples the collocation points, exports the dataset and checks it.

```bash
cd src/CFD/synthetic
python run_pipeline.py           # the default pipeline
python run_pipeline.py --full    # also runs the mesh convergence and sensitivity studies (~30 min)
python operating_points.py       # writes the four datasets in the table above
```

The pipeline runs single-threaded by default, which makes the labels reproducible bit for bit. Passing `--threads 8` is faster, but the threaded solvers sum things in a slightly different order each time, so two runs then differ by around 1e-11.

## Training

The XPINN sweep is run in three steps, which mirror the three training stretches:

```bash
python src/experiments/sweep_datasets.py --points grad03 grad06 grad10 grad12 --seeds 0 1 2 3
python src/experiments/extend_sweep.py                                        # 25k to 50k
python src/experiments/extend_sweep.py --from-epoch 50000 --to-epoch 100000   # 50k to 100k
```

The vanilla PINN is trained to 50,000 steps and then resumed from its checkpoint, so that it keeps its optimizer state, while the data-only network is simply trained from scratch for the full 100,000 steps:

```bash
python src/baselines/run_baselines.py --methods vanilla_pinn --epochs 50000 --seeds 0 1 2 3
python src/baselines/run_baselines.py --methods vanilla_pinn --epochs 100000 --resume 50000 --seeds 0 1 2 3
python src/baselines/run_baselines.py --methods blackbox_mlp --epochs 100000 --seeds 0 1 2 3
```

A full 100,000-step XPINN run took about two and a half hours on our GPU. Checkpoints are written to `results/checkpoints/` but are not tracked by git, while the summary JSON for each run is, which means the figures can be rebuilt from a fresh clone without any retraining:

```bash
python src/experiments/make_convergence_figure.py
python src/experiments/make_partition_figure.py
```

## Experiments

Each ablation in the paper has its own script in `src/experiments/` or `src/ablation/`:

| Script | What it tests |
| --- | --- |
| [`decomposition_ablation.py`](src/experiments/decomposition_ablation.py) | Moving the boundaries between the four networks, and turning off individual loss terms |
| [`inlet_pressure_ablation.py`](src/ablation/inlet_pressure_ablation.py) | Which pressure observations `k` needs in order to be identifiable |
| [`interface_weight_test.py`](src/experiments/interface_weight_test.py) | How the weight on the interface loss trades `k` accuracy against SCPG accuracy |
| [`source_term_test.py`](src/experiments/source_term_test.py) | Using the simulation's continuity equation, with the source term, instead of `div u = 0` |
| [`noise_robustness_test.py`](src/experiments/noise_robustness_test.py) | Adding measurement noise to the observations |
| [`observation_count_test.py`](src/experiments/observation_count_test.py) | Training on 20, 45, 90 or 180 observations |
| [`flow_transfer_100k.py`](src/experiments/flow_transfer_100k.py) | Putting the recovered `k` back into the simulation at different inflow rates |
| [`fem_baseline.py`](src/baselines/fem_baseline.py) | A classical finite-element inversion for `k`, as a reference point |

## Repository layout

| Folder | What's in it |
| --- | --- |
| [`src/CFD/`](src/CFD) | The finite-element simulation, its verification and the dataset export |
| [`src/xpinn_hepatic_colab.py`](src/xpinn_hepatic_colab.py) | The XPINN itself. It started life as a Colab notebook, which is why it reads top to bottom |
| [`src/baselines/`](src/baselines) | The vanilla PINN, the data-only network and the finite-element inversion |
| [`src/ablation/`](src/ablation) | A small harness that loads the XPINN without training it, and the inlet-pressure ablation |
| [`src/experiments/`](src/experiments) | The training sweeps, the ablations and the figure scripts |
| [`data/`](data) | The datasets, meshes, collocation points and the simulation's validation results |
| [`figures/`](figures) | Every generated figure, saved as PNG, PDF and SVG |

## Limitations

The lobule here is idealized and two-dimensional, the flow is steady, and blood is treated as a Newtonian fluid, so the model leaves out pulsatile flow, the way blood's viscosity changes in very small vessels, and any interaction between neighboring lobules. The permeability is a single number for the whole sinusoidal bed, even though real tissue is anisotropic and, as it scars, uneven. Finally, every observation the networks see comes from our own simulation. The results show what is recoverable in principle from this kind of data, but they have not been tested on measurements from real patients.
