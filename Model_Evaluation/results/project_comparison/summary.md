# Original vs Gauss-flux Deep Potential: Plummer evaluation

Team checkpoints from `weights/plummer_stable/` (`best` state), lr 3e-3, no clipping, 32,768 clean Plummer points. Original = stationarity + negative-density loss; ours = original + Gauss-law flux terms with lower and upper mass bounds (`lohi`). Evaluation radii 0.05 ≤ r ≤ 10.

Seeds per arm: original_notebook=1, original=10, ours=10, original_12k=5, ours_12k=5. Values are mean ± std across independently trained seeds (lower is better). "Collapsed" = gradient rel. L2 > 0.9 (flat, zero-mass potential).

| Arm | Collapsed | Potential rel. L2 (gauge-aligned) | Gradient (force) rel. L2 | Density rel. L2 | Enclosed mass rel. L2 | Circular speed rel. L2 | Negative-density fraction |
|---|---|---|---|---|---|---|---|
| original, notebook checkpoint | 1/1 | 0.4366 | 1.0000 | 1.0000 | 1.0000 | 0.9999 | 0.0211 |
| original loss, 3k steps | 0/10 | 0.0703 ± 0.0127 | 0.1261 ± 0.0144 | 0.1140 ± 0.0186 | 1.2129 ± 0.2081 | 0.2264 ± 0.0315 | 0.0251 ± 0.0034 |
| ours (Gauss flux), 3k steps | 0/10 | 0.0211 ± 0.0021 | 0.1066 ± 0.0107 | 0.1313 ± 0.0134 | 0.2828 ± 0.0302 | 0.0694 ± 0.0047 | 0.0551 ± 0.0069 |
| original loss, 12k steps | 0/5 | 0.0425 ± 0.0059 | 0.1100 ± 0.0061 | 0.1022 ± 0.0030 | 0.9755 ± 0.0999 | 0.1802 ± 0.0146 | 0.0265 ± 0.0036 |
| ours (Gauss flux), 12k steps | 0/5 | 0.0203 ± 0.0011 | 0.0983 ± 0.0132 | 0.1155 ± 0.0099 | 0.3924 ± 0.0227 | 0.0869 ± 0.0041 | 0.0363 ± 0.0033 |

## Paired difference: ours − original (same training seed and length)

Negative = the Gauss-flux loss reduced the error. "↓/↑" counts seeds where ours was better/worse.

| Comparison | Potential rel. L2 (gauge-aligned) | Gradient (force) rel. L2 | Density rel. L2 | Enclosed mass rel. L2 | Circular speed rel. L2 | Negative-density fraction |
|---|---|---|---|---|---|---|
| ours (Gauss flux), 3k steps vs original loss, 3k steps | -0.0493 ± 0.0126 (10↓/0↑) | -0.0195 ± 0.0207 (8↓/2↑) | 0.0173 ± 0.0233 (3↓/7↑) | -0.9301 ± 0.2202 (10↓/0↑) | -0.1570 ± 0.0329 (10↓/0↑) | 0.0300 ± 0.0078 (0↓/10↑) |
| ours (Gauss flux), 12k steps vs original loss, 12k steps | -0.0222 ± 0.0054 (5↓/0↑) | -0.0117 ± 0.0126 (4↓/1↑) | 0.0133 ± 0.0097 (0↓/5↑) | -0.5831 ± 0.0847 (5↓/0↑) | -0.0933 ± 0.0124 (5↓/0↑) | 0.0098 ± 0.0046 (0↓/5↑) |

## Provenance

- Evaluation points: see `per_model/run.json` (sha256 of points recorded there).
- Notebook checkpoint: `PINN/notebooks/plummer_sphere_phi.pth`, sha256 `b634d617748b55df…`.
- Team checkpoints: `weights/plummer_stable/` (training details in `weights/README.md`); sha256 of every file evaluated is in `checkpoints_sha256.json`.
