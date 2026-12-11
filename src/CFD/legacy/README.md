# legacy

This folder holds the versions of the lobule model that came before the current model. None of the current code imports these versions, and they are not meant to be run as they are. They are kept as a record of what we tried and why each version was replaced, since several of the lessons carried directly into the final design.

## original

The first model was a set of channels in the plane. The portal vein and hepatic artery entered from the left edge, the sinusoidal bed narrowed into a small opening, and the central vein was a disc whose far half acted as a pressure outlet.

This version had two separate problems. The numerical problem was a sharp corner of about 250° where the sinusoidal bed met the central vein, together with flat inflow profiles that conflicted with the no-slip walls at the inlets. The corner and the inflow profiles together held the mesh convergence rate to 0.62 instead of the roughly 2 that the elements should give, and halving the error would have required about nine times as many cells.

The physical problem was that the inflow speeds, 5 to 10 mm/s, were far too high for the permeability we were using. The resulting pressure gradient was around 1030 mmHg and the sinusoidal speed about 13,500 µm/s, compared with roughly 3 mmHg and a few hundred µm/s in a real liver. Since both inlets had the same diameter, the portal-to-arterial flow split was also reversed, at about 1:2 instead of 3:1.

This version also ran as a time-dependent simulation, but the only quantity that changed over time was a uniform pressure at the outlet. Adding a constant to the pressure does not change the velocity, so the "transient" flow was in fact steady throughout.

## yjunction_inplane_bc

The second model introduced the Y-junction, where the portal and arterial branches merge before the sinusoidal bed. This version removed the sharp corner and the flat inflow, and it was the first version to converge at the expected rate once the mesh near the sinusoid walls was refined to resolve the thin boundary layer there.

The central vein, however, was still a disc with an outlet along its far edge. Seen from above, the central vein runs perpendicular to the plane, so blood cannot cross the disc and leave from the other side. This geometric inconsistency, rather than any numerical issue, was the reason the version was replaced.

## transverse_slice

The third model was a closed slice across the lobule, with the three vessels as discs and no Y-junction. It performed the best numerically of the three versions, with a grid convergence index of 0.0004%, and it introduced the approach of representing flow into and out of the plane as a source term, which the current model still uses. However, this version turned the portal and arterial branches into boundaries and lost the Y-junction that the four-region XPINN requires.

## Running the legacy versions

The scripts import `config` as a top-level module, so they require the current `synthetic/` folder on the path, for example:

```bash
cd src/CFD/legacy/original
PYTHONPATH=../../synthetic python solve_flow.py
```

The meshes and sampled data that these versions produced are not included, since they took up tens of megabytes and nothing else uses them, so rerunning any version requires rebuilding its geometry first.
