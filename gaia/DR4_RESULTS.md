# Gaia DR4 flows (30 epochs) vs the DR3 flows

Same recipe for both: 16 normalizing flows, 16 units, 30 epochs, batch 1024, seeds 0-15, same selection (RV present, RUWE < 1.4,
parallax S/N > 10, parallax > 1 mas, `random_index` slice). DR3: 549,189 stars (`weights/gaia_flows/`). DR4: 791,581 stars
(`gaiadr4.gaia_source`, `random_index < 100,000,000`; see [`DR4_DATA.md`](DR4_DATA.md)), trained on Expanse. Script: `compare_flows_dr3_dr4.py`.
Numbers: `figures/dr3_vs_dr4_30ep.json`.

## Summary

| | DR3 | DR4 |
|---|---|---|
| stars in training set | 549,189 | 791,581 |
| optimizer steps per flow | 16,110 | 23,220 |
| final training loss (mean ± sd over 16 flows) | 7.942 ± 0.013 | 7.554 ± 0.025 |
| flow-to-flow scatter of ∂f/∂q (relative) | 0.43 | 0.43 |
| flow-to-flow scatter of ∂f/∂p (relative) | 0.48 | 0.46 |
| mean pairwise correlation of ∂f/∂q between flows | 0.845 | 0.845 |
| mean pairwise correlation of ∂f/∂p between flows | 0.810 | 0.827 |
| median S/N of the 16-flow mean, ∂f/∂(x,y,z) | 4.4, 5.1, 6.6 | 4.2, 4.8, 7.0 |
| median S/N of the 16-flow mean, ∂f/∂(vx,vy,vz) | 6.1, 4.5, 7.2 | 7.5, 5.3, 9.2 |
| median G | 13.7 | 14.8 |
| velocity dispersion (vx, vy, vz) [km/s] | 41, 30, 21 | 49, 36, 26 |

All 16 DR4 flows finished with 100% finite gradients.

## What it shows

1. **The flows agree no better with 44% more stars.** Flow-to-flow scatter and correlation are practically unchanged
   (∂f/∂q 0.43 → 0.43, ∂f/∂p 0.48 → 0.46). The DR3 "heavy-noise regime" (see `gauss_flux/RESULTS.md`) is still there. Ensemble
   S/N is about 4-9 in both, slightly better for the velocity gradients in DR4. The most direct lever is the epoch sweep (60/90/120),
   which is running.
2. **The lower DR4 loss is not an improvement.** The loss is a negative log-likelihood on *different stars*, so its absolute value
   cannot be compared between releases. Only the spread between flows can (DR4 is a bit wider: 7.51-7.63 vs 7.92-7.96, one flow near 7.63).
3. **The DR4 sample is different, not just bigger.** Same cuts, but DR4 stars are fainter (median G 14.8 vs 13.7, tail to G ≈ 18.6 vs 16.2)
   and farther (median distance 0.66 vs 0.61 kpc), and the velocity dispersion is 15-20% larger. We have not diagnosed why. Candidates:
   DR4's smaller parallax errors admit fainter stars through the S/N > 10 cut; fainter RVs have larger errors that inflate the dispersion;
   a different mix of stellar populations. None of these was tested.

## Definitions

- **relative scatter** = sqrt(mean over stars and components of the variance across the 16 flows) / sqrt(mean of (16-flow mean)²), after
  the same 99.9% outlier clip as `gaia_phi.py`. (The DR3 text in `RESULTS.md` says "about 60%"; that number came from a different,
  unrecorded definition. With this one, DR3 gives 0.43 and 0.48.)
- **pairwise correlation** = Pearson correlation of the flattened gradient arrays, averaged over the 120 flow pairs.
- **S/N** = |16-flow mean| / (std across flows / √16), median over stars.

## Figures

![samples](figures/dr3_vs_dr4_30ep_1_samples.png)
![loss](figures/dr3_vs_dr4_30ep_2_loss.png)
![agreement](figures/dr3_vs_dr4_30ep_3_flow_agreement.png)
![snr](figures/dr3_vs_dr4_30ep_4_ensemble_SN.png)

## Potential fits: DR3 flows vs DR4 flows

Same recipe on both (`gaia_phi.py`, 3,000 steps, lr 3e-3, seeds 0-2, best checkpoint by the stationarity loss), 10 configurations x 3 seeds
each. DR3 results: `phi_results/`; DR4 results: `phi_dr4/` (metrics) and `weights/gaia_phi_dr4/` (30 trained networks). Script: `compare_phi_dr3_dr4.py`;
numbers in `figures/phi_dr3_vs_dr4.json`. Default pool (centres within 0.5 kpc of the Sun), mean ± sd over 3 seeds:

| config | ρ_sun DR3 | ρ_sun DR4 | Σ(<1 kpc) DR3 | Σ(<1 kpc) DR4 |
|---|---|---|---|---|
| baseline | 0.029 ± 0.004 | 0.031 ± 0.004 | 10.8 ± 2.1 | 20.7 ± 8.8 |
| monopos | 0.042 ± 0.006 | 0.053 ± 0.006 | 32.6 ± 10.9 | 69.3 ± 3.4 |
| lower w=0.1 | 0.117 ± 0.009 | 0.113 ± 0.010 | 101.7 ± 22.8 | 112.1 ± 3.9 |
| lower w=0.3 | 0.122 ± 0.014 | 0.124 ± 0.006 | 114.2 ± 6.1 | 117.0 ± 10.4 |
| lower w=1 | 0.119 ± 0.005 | 0.116 ± 0.001 | 106.9 ± 7.9 | 113.9 ± 14.1 |
| lohi ≤1.3·M_bar | 0.097 ± 0.002 | 0.101 ± 0.001 | 12.2 ± 4.8 | 16.1 ± 3.4 |
| lohi ≤1.6·M_bar | 0.106 ± 0.002 | 0.109 ± 0.006 | 21.5 ± 3.4 | 22.9 ± 1.2 |

Units: ρ in M☉/pc³ (literature about 0.10), Σ in M☉/pc² (literature about 70). Wide-pool variants are in the JSON.

![density](figures/phi_dr3_vs_dr4_1_density.png)
![enclosed mass](figures/phi_dr3_vs_dr4_2_enclosed_mass.png)

What it shows:

1. **DR4 reproduces the DR3 result; it does not improve it.** The baseline still gives ρ about 0.03 (a third of the literature value) and M_enc/M_bar of 0.3-0.6,
   i.e. less mass than the baryons alone. Adding the flux loss brings ρ to 0.10-0.13 in both releases.
2. **The `lohi` arm lands on the literature density in both** (DR4: 0.101 and 0.109 for caps of 1.3 and 1.6 M_bar).
3. **The surface-density problem is unchanged.** `lower` overshoots Σ(<1 kpc) (about 110 vs 70) and `lohi` undershoots it (16-23). Neither release fixes this.
4. **One difference larger than the seed scatter:** `monopos` Σ(<1 kpc) is 69 ± 3 on DR4 vs 33 ± 11 on DR3. The cause is not understood and this is a single configuration.
5. **Wide pool (`pool-rmax 0.6`)**: DR4 `lohi` runs are noisier (Σ 30 ± 17 and 36 ± 14 vs 15 ± 5 and 22 ± 5 on DR3). Only 3 seeds each.

## Epoch sweep: 30 vs 60 epochs (90 and 120 cancelled)

Same data, seeds and recipe, 16 flows each (`compare_flows_dr3_dr4.py ... --no-samples`; figures `figures/dr4_30ep_vs_60ep_*.png`, numbers in `figures/dr4_30ep_vs_60ep.json`).

| | 30 epochs | 60 epochs |
|---|---|---|
| final training loss (mean ± sd over 16 flows) | 7.554 ± 0.025 | 7.559 ± 0.020 |
| flow-to-flow scatter, ∂f/∂q / ∂f/∂p | 0.428 / 0.457 | 0.421 / 0.448 |
| pairwise correlation, ∂f/∂q / ∂f/∂p | 0.845 / 0.827 | 0.849 / 0.832 |
| ensemble S/N, ∂f/∂x | 4.2 | 4.2 |

Doubling the training changed nothing measurable: the loss flattens by about epoch 30 (the 60-epoch curve is identical to the 30-epoch one for
the first 30 epochs because the seeds are the same, then stays at 7.56), and the scatter between flows stays at about 0.43. So the flow-to-flow
noise is not under-training; it is intrinsic to a single flow's density estimate, and averaging the 16 flows is what reduces it.
The planned 90- and 120-epoch batches were cancelled on that basis (not run to completion; no result for them).

![loss](figures/dr4_30ep_vs_60ep_2_loss.png)
![agreement](figures/dr4_30ep_vs_60ep_3_flow_agreement.png)

## Not done yet

- Potential fits on the 60-epoch flows (the 30-epoch flows are the working set; the 60-epoch ones can be used with `FLOWS=flows_dr4_e60` in `run_gaia_phi_sweep.sbatch`).
- Whether the DR4-vs-DR3 differences in the sample (fainter, slightly farther, larger velocity dispersion) matter for the fits.
