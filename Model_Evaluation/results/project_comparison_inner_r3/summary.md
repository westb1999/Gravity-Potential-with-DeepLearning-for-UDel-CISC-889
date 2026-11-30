# Original vs Gauss-flux Deep Potential: Plummer evaluation

Team checkpoints from `weights/plummer_stable/` (`best` state), lr 3e-3, no clipping, 32,768 clean Plummer points. Original = stationarity + negative-density loss; ours = original + Gauss-law flux terms with lower and upper mass bounds (`lohi`). Evaluation radii 0.05 ≤ r ≤ 3.

Seeds per arm: original_notebook=1, original=10, ours=10, original_12k=5, ours_12k=5. Values are mean ± std across independently trained seeds (lower is better). "Collapsed" = gradient rel. L2 > 0.9 (flat, zero-mass potential).

| Arm | Collapsed | Potential rel. L2 (gauge-aligned) | Gradient (force) rel. L2 | Density rel. L2 | Enclosed mass rel. L2 | Circular speed rel. L2 | Negative-density fraction |
|---|---|---|---|---|---|---|---|
| original, notebook checkpoint | 1/1 | 0.2545 | 1.0000 | 1.0000 | 1.0000 | 0.9999 | 0.0000 |
| original loss, 3k steps | 0/10 | 0.0103 ± 0.0025 | 0.1030 ± 0.0156 | 0.1139 ± 0.0186 | 0.0921 ± 0.0231 | 0.0344 ± 0.0056 | 0.0000 ± 0.0001 |
| ours (Gauss flux), 3k steps | 0/10 | 0.0120 ± 0.0027 | 0.1044 ± 0.0110 | 0.1312 ± 0.0134 | 0.0259 ± 0.0085 | 0.0281 ± 0.0044 | 0.0004 ± 0.0005 |
| original loss, 12k steps | 0/5 | 0.0110 ± 0.0007 | 0.0968 ± 0.0056 | 0.1021 ± 0.0030 | 0.0233 ± 0.0085 | 0.0237 ± 0.0009 | 0.0000 ± 0.0000 |
| ours (Gauss flux), 12k steps | 0/5 | 0.0108 ± 0.0023 | 0.0956 ± 0.0135 | 0.1154 ± 0.0098 | 0.0191 ± 0.0036 | 0.0237 ± 0.0031 | 0.0000 ± 0.0000 |

## Paired difference: ours − original (same training seed and length)

Negative = the Gauss-flux loss reduced the error. "↓/↑" counts seeds where ours was better/worse.

| Comparison | Potential rel. L2 (gauge-aligned) | Gradient (force) rel. L2 | Density rel. L2 | Enclosed mass rel. L2 | Circular speed rel. L2 | Negative-density fraction |
|---|---|---|---|---|---|---|
| ours (Gauss flux), 3k steps vs original loss, 3k steps | 0.0017 ± 0.0037 (3↓/7↑) | 0.0014 ± 0.0224 (6↓/4↑) | 0.0173 ± 0.0233 (3↓/7↑) | -0.0662 ± 0.0219 (10↓/0↑) | -0.0062 ± 0.0066 (8↓/2↑) | 0.0004 ± 0.0005 (0↓/7↑) |
| ours (Gauss flux), 12k steps vs original loss, 12k steps | -0.0002 ± 0.0022 (3↓/2↑) | -0.0011 ± 0.0149 (2↓/3↑) | 0.0133 ± 0.0097 (0↓/5↑) | -0.0042 ± 0.0066 (3↓/2↑) | -0.0001 ± 0.0030 (2↓/3↑) | 0.0000 ± 0.0000 (0↓/0↑) |

## Provenance

- Evaluation points: see `per_model/run.json` (sha256 of points recorded there).
- Notebook checkpoint: `PINN/notebooks/plummer_sphere_phi.pth`, sha256 `b634d617748b55df…`.
- Team checkpoints: `weights/plummer_stable/` (training details in `weights/README.md`); sha256 of every file evaluated is in `checkpoints_sha256.json`.
