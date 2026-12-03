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

## Not done yet

- The potential fits (`gaia_phi.py`: baseline / lower / lohi) on the DR4 flows, i.e. the actual DR3-vs-DR4 comparison of Φ and the
  flux-loss arms. That is the comparison the group cares about; this page only compares the flows.
- The 60 / 90 / 120-epoch flows (in progress on Expanse).
