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

1. **DR4 reproduces the DR3 result; it does not improve it.** At 30 epochs the baseline still gives ρ about 0.03 (a third of the literature value; it improves with longer training, see the length sweep below) and M_enc/M_bar of 0.3-0.6,
   i.e. less mass than the baryons alone. Adding the flux loss brings ρ to 0.10-0.13 in both releases.
2. **The `lohi` arm lands on the literature density in both** (DR4: 0.101 and 0.109 for caps of 1.3 and 1.6 M_bar).
3. **The surface-density problem is unchanged.** `lower` overshoots Σ(<1 kpc) (about 110 vs 70) and `lohi` undershoots it (16-23). Neither release fixes this.
4. **One difference larger than the seed scatter:** `monopos` Σ(<1 kpc) is 69 ± 3 on DR4 vs 33 ± 11 on DR3. The cause is not understood and this is a single configuration.
5. **Wide pool (`pool-rmax 0.6`)**: DR4 `lohi` runs are noisier (Σ 30 ± 17 and 36 ± 14 vs 15 ± 5 and 22 ± 5 on DR3). Only 3 seeds each.

## Old vs new loss, 30 to 120 epochs of potential training

`gaia_phi.py`, 3 seeds per cell, run on Expanse (`run_gaia_phi_sweep.sbatch`), once on the 30-epoch flows (`phi_sweep/`) and once on the 60-epoch flows
(`phi_sweep_e60/`); weights in `weights/gaia_phi_dr4_sweep/`. **old** = the original Deep Potential loss only (stationarity + negative-density penalty).
**new** = Gauss-law flux (`lohi`, M_enc ≤ 1.3 or 1.6 × M_bar) + exterior vacuum penalty (weight 1) + mean gauge pin (weight 1, reference 0).
epochs = steps / 100 (Φ sees about 100k stars; 100 steps of batch 1024 per epoch). Script `compare_phi_sweep.py`, numbers in `figures/phi_sweep_old_vs_new.json`.
"best" = checkpoint with the lowest 50-step mean stationarity loss, "final" = last step. 30-epoch flows, mean ± sd over 3 seeds:

| model | epochs | ρ_sun best | Σ(<1 kpc) best | ρ_sun final | Σ(<1 kpc) final |
|---|---|---|---|---|---|
| old | 30 | 0.039 ± 0.015 | 38 ± 27 | 0.064 ± 0.004 | 82 ± 6 |
| old | 60 | 0.060 ± 0.024 | 72 ± 41 | 0.079 ± 0.006 | 106 ± 4 |
| old | 90 | 0.064 ± 0.026 | 80 ± 46 | 0.091 ± 0.010 | 114 ± 1 |
| old | 120 | 0.080 ± 0.003 | 114 ± 2 | 0.081 ± 0.005 | 121 ± 9 |
| new ≤1.3·M_bar | 30 | 0.105 ± 0.006 | 7.7 ± 3.0 | 0.114 ± 0.004 | 8.9 ± 0.7 |
| new ≤1.3·M_bar | 120 | 0.113 ± 0.008 | 8.6 ± 3.5 | 0.122 ± 0.002 | 12.8 ± 0.9 |
| new ≤1.6·M_bar | 30 | 0.118 ± 0.013 | 14.6 ± 1.2 | 0.119 ± 0.004 | 13.6 ± 1.2 |
| new ≤1.6·M_bar | 120 | 0.123 ± 0.003 | 13.9 ± 0.7 | 0.142 ± 0.001 | 17.1 ± 0.6 |

Literature: ρ ≈ 0.10 M☉/pc³, Σ(<1 kpc) ≈ 70 M☉/pc². Full table (all lengths, both flow sets, both checkpoints) is in the JSON; the 60-epoch flows give the same picture within seed scatter.

![physical](figures/phi_sweep_old_vs_new_1_physical.png)
![final checkpoint](figures/phi_sweep_old_vs_new_2_physical_final.png)
![loss and seeds](figures/phi_sweep_old_vs_new_3_loss_and_seeds.png)

What it shows:

1. **The old model's local density was partly a training-length effect.** At 30 epochs it gives ρ ≈ 0.04, but it keeps improving: ρ ≈ 0.08 by 120 epochs
   (within about 20% of the literature value), with its stationarity loss still falling (0.551 → 0.547 at 120 epochs). It has not clearly converged by 120 epochs.
   The earlier statement that the baseline gives about a third of the literature density holds at 30 epochs only.
2. **The old model is much less consistent.** Its seed scatter is large at short lengths (ρ sd 0.015-0.026, Σ sd 27-46) and its best checkpoint jumps between seeds.
   The new model is tight from 30 epochs (ρ sd 0.003-0.013).
3. **The new model gets a physical enclosed mass immediately.** M_enc/M_bar ≥ 1.09 at 0.1 kpc and ≥ 1.1 at every radius from 30 epochs. The old model is below 1
   at 0.1 kpc even at 120 epochs (0.82), i.e. less mass than the baryons alone.
4. **The new model's ρ is 5-25% above the literature value** (0.105-0.123 at the best checkpoint; the ≤1.6 cap at the final checkpoint drifts up to 0.142 by 120 epochs),
   while the old model approaches it from below. At 120 epochs both are of similar accuracy in ρ; the difference is speed and consistency, not the final density.
5. **Σ(<1 kpc) is wrong for both, in opposite directions:** the old model overshoots (114-131 vs 70) and the new one undershoots badly (8-17).
   Adding the exterior penalty and the pin made the new model's Σ lower than the flux loss alone (flux only at 30 epochs: 16 and 23; with both: 8 and 15).
   We have not tested why (a plausible cause is that the exterior vacuum penalty suppresses mass beyond R and thins the vertical column).
6. **Checkpoint rule caveat.** For the new model the "best" checkpoint is the same at 60, 90 and 120 epochs for every seed: it is reached before step 6,000 and never beaten
   by the noisy 50-step loss afterwards, so the best-checkpoint numbers are flat beyond 60 epochs by construction. The final-checkpoint numbers still change (e.g. ρ 0.119 → 0.142 for the ≤1.6 cap).
   The stationarity loss the old model reaches (0.547) is slightly lower than the new model's (0.549): the constraints cost a little fit to the flow gradients.
7. **The two flow sets (30 and 60 epochs) give the same results** within seed scatter, as expected from `Epoch sweep: 30 vs 60 epochs` below.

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
