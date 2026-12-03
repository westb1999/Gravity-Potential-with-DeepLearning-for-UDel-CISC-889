# Trained weights

"Training length" is given in **optimizer steps**, because the potential networks are trained on random minibatches (1024 points per step), not by passes over the data. Epoch equivalents are in brackets: steps x 1024 / number of data points.

Every potential `.pt` file is a dict with two state dicts for `PhiNN(n_dim=3, n_hidden=3, n_features=128)`: `"best"` (the checkpoint with the lowest 50-step mean stationarity loss, checked every 50 steps; unsupervised, no truth used) and `"final"` (last step).

## Summary

| Folder | Runs | Training length per run | Data |
|---|---|---|---|
| `plummer_stable/` | 300 | 3,000 steps (280 runs) or 12,000 steps (20 runs) | 32,768 Plummer points |
| `plummer_noise/` | 560 | 3,000 steps | 1,024 to 32,768 Plummer points |
| `gaia_phi/` | 12 | 3,000 steps | about 100,000 Gaia stars (flow outputs) |
| `gaia_flows/` | 16 flows | 30 epochs each (about 16,100 steps) | 549,189 Gaia stars |
| `gaia_flows_dr4/` | 16 flows | 30 epochs each (23,220 steps) | 791,581 Gaia DR4 stars |
| `gaia_flows_dr4_e60/` | 16 flows | 60 epochs each (46,440 steps) | 791,581 Gaia DR4 stars |
| `gaia_phi_dr4_sweep/` | 72 | 3,000 to 12,000 steps (30 to 120 epochs) | about 100,000 Gaia DR4 stars; old vs new loss, 3 seeds, 30- and 60-epoch flows |
| `gaia_phi_dr4/` | 30 | 3,000 steps | about 100,000 Gaia DR4 stars (flow outputs from `gaia_flows_dr4/`) |

## `plummer_stable/` (300 runs)

Plummer sphere (G = M = a = 1), 32,768 points, flow-ensemble gradients (mean of an ensemble of normalizing flows, as in the repo notebook), no added noise. 3,000 steps is about 94 epochs; 12,000 steps is about 375 epochs. Optimizer RAdam, decay 0.9992 every 10 steps.

Arms: `baseline` (stationarity only), `geom` (mono + pos flux terms), `lower`, `lohi` (lower + upper).

| Arm | 3,000-step runs | 12,000-step runs | Learning rates (seeds per rate) |
|---|---|---|---|
| baseline | 70 | 10 | 3,000 steps: 5e-4, 1e-3, 3e-3, 2e-2 (10 each); 1e-2, 5e-2 (15 each: 10 without and 5 with gradient clipping). 12,000 steps: 3e-3, 1e-2 (5 each) |
| geom | 70 | 0 | same as baseline's 3,000-step runs |
| lower | 70 | 0 | same as baseline's 3,000-step runs |
| lohi | 70 | 10 | same as baseline (both lengths) |

Total: 4 x 70 + 20 = 300.

## `plummer_noise/` (560 runs)

All 3,000 steps (about 94 epochs for the full 32,768-point set), 10 seeds per cell, lr 3e-3 or 1e-2, four arms (`baseline`, `geom`, `lower`, `lohi`). 4 arms x 2 learning rates x 7 conditions x 10 seeds = 560. The 7 conditions:

- noise sigma 0.004, 0.016 or 0.05 added to the flow gradients (all 32,768 points)
- clean data subsampled to 1,024, 2,048, 4,096 or 8,192 points (3,000 steps is then about 3,000, 1,500, 750 or 375 epochs)

## `gaia_phi/` (12 runs)

Potential trained on the Gaia flow ensemble's gradients (`gaia_flows/`), 3,000 steps of 1,024 points drawn from about 100,000 stars (about 31 epochs), lr 3e-3, seeds 0, 1, 2. Four configurations x 3 seeds:

| File prefix | Configuration |
|---|---|
| `baseline_bs1_w1_...` | stationarity only |
| `lower_bs1_w0.3_..._pr0.6` | lower bound M_enc >= M_bar, flux weight 0.3 |
| `lohi_hi1.3_..._pr0.6` | M_bar <= M_enc <= 1.3 M_bar |
| `lohi_hi1.6_..._pr0.6` | M_bar <= M_enc <= 1.6 M_bar |

`pr0.6`: the sphere pool was widened (centres within 0.6 kpc of the Sun instead of the default 0.5). Units: 1 kpc, 100 km/s (see `gaia/gaia_phi_defs.py`).

## `gaia_flows/` (16 files)

One normalizing flow per file (16-unit flow, batch 1024), each trained for 30 epochs (16,110 steps) on all 549,189 Gaia DR3 stars in the sample. A file stores the first 100,000 stars' `q`, `p`, flow density `f`, gradients `dq`, `dp`, and the training-loss history. The flows disagree with each other by about 60% of the mean gradient. Together they are the input to `gaia_phi/`.

## `gaia_flows_dr4/` (16 files)

Same recipe as `gaia_flows/` (16-unit flow, batch 1024, seeds 0-15, 30 epochs = 23,220 steps), trained on Expanse on 791,581 Gaia **DR4** stars (`gaiadr4.gaia_source`, RV present, RUWE < 1.4, parallax S/N > 10, parallax > 1 mas, `random_index < 100,000,000`; see `gaia/DR4_DATA.md`). Same file layout as `gaia_flows/`. Never mix these with the DR3 flows or stars: the same star has different measurements in the two releases. Comparison with DR3: `gaia/DR4_RESULTS.md`.

## `gaia_flows_dr4_e60/` (16 files)

Identical to `gaia_flows_dr4/` (same data, seeds 0-15, same recipe) except trained for 60 epochs (46,440 steps). The loss and the flow-to-flow scatter are the same as at 30 epochs (`gaia/DR4_RESULTS.md`), so 60 epochs gives no benefit; kept for comparison. The planned 90 and 120-epoch flows were cancelled.

## `gaia_phi_dr4_sweep/` (72 files)

Old-vs-new potential sweep (`gauss_flux/sbatch/run_gaia_phi_sweep.sbatch`): `flows30/` trained on the 30-epoch DR4 flows, `flows60/` on the 60-epoch flows. Per folder: 3 models (old = `baseline`; new = `lohi` ≤1.3 or ≤1.6 x M_bar with `_ext1_pin1`) x training length `st3000/6000/9000/12000` (= 30/60/90/120 epochs at 100 steps per epoch) x seeds 0-2. Same file format as `gaia_phi_dr4/`; metrics in `gaia/phi_sweep/` and `gaia/phi_sweep_e60/`. Results: `gaia/DR4_RESULTS.md`.

## `gaia_phi_dr4/` (30 files)

Same as `gaia_phi/` but trained on the DR4 flow gradients: 3,000 steps of 1,024 points, lr 3e-3, seeds 0, 1, 2. Ten configurations x 3 seeds (baseline, monopos, lower w=0.1/0.3/1, lohi capped at 1.3 and 1.6 x M_bar, each with the default sphere pool; plus lower w=0.3 and both lohi on the wide pool `pr0.6`). Each file is a dict `{best, final}` for `PhiNN(3, 3, 128)`; per-run metrics are in `gaia/phi_dr4/`.

## Caveats

- 3 seeds per Gaia configuration; 10 per Plummer cell.
- The Plummer gradients were estimated with the flow ensemble used in my experiments (16 flows by default in `gauss_flux/ablation_s.py::build_dataset`). The repo's `PINN/plummer_flow/` has only 4, so regenerating the data will give slightly different gradients.
- File names encode the configuration (arm, seed, lr, noise, n_data); per-run metrics are in `gaia/phi_results/` for Gaia and in the cluster result JSONs (not in the repo) for Plummer.
