# Model_Evaluation — Plummer-sphere model evaluator

## Status and scientific scope
This folder evaluates the team's **trained** gravitational-potential networks against the analytic Plummer sphere, comparing the **original Deep Potential loss** (Green et al.) with **our modified loss** (the Gauss-law flux terms). Nothing here is retrained: every model is a checkpoint already committed to the repo. The evaluator is an independent implementation, not the paper's evaluation code.

| Name in `project_models.py` | Checkpoints | Loss |
|---|---|---|
| `original` | `weights/plummer_stable/baseline_…_st3000_nd64_lr0.003_cl0_seed{0-9}.pt` | stationarity (CBE) + negative-density penalty |
| `ours` | `weights/plummer_stable/lohi_…_st3000_nd64_lr0.003_cl0_seed{0-9}.pt` | original + Gauss-law flux hinges with lower and upper mass bounds |
| `original_12k`, `ours_12k` | same, `st12000`, seeds 0-4 | the same two losses trained for 12,000 steps |
| `original_notebook` | `PINN/notebooks/plummer_sphere_phi.pth` | original loss, as trained in the notebook (lr 5e-2, 500 epochs) |

All `weights/` models share the architecture (PhiNN, 3×128 sigmoid), the data (32,768 clean Plummer points, flow-ensemble gradients), the optimizer (RAdam, lr 3e-3), and the checkpoint rule ("best" = lowest 50-step mean stationarity loss, chosen without the truth). The same seed gives the same initialization and minibatch order, so each `ours` seed is compared with the `original` run of the same seed. Training details: `../weights/README.md` and `../gauss_flux/README.md`.

**Not included.** No Plummer checkpoints exist yet for the gauge-invariance term or the exterior vacuum penalty, so neither is evaluated here. The gauge term is off by default in `PINN/scripts/potential_torch.py` (`beta1=0`). As written it has a shape error (`phi(q)` is (N,1), `p**2` is (N,3)), and it forces Φ = −p² per star, which does not hold for a Plummer sphere (`gauss_flux/gauge_pin_check.py`).

References:
- Paper: https://arxiv.org/abs/2011.04673
- Author implementation: https://github.com/gregreen/deep-potential
- Proposal-linked implementation: https://github.com/tingyuansen/deep-potential
- Proposal-linked notebook: https://github.com/tingyuansen/deep-potential/blob/master/notebooks/plummer_sphere_example.ipynb

## Results
Full tables: `results/project_comparison/summary.md` (all radii, 0.05 ≤ r ≤ 10) and `results/project_comparison_inner_r3/summary.md` (0.05 ≤ r ≤ 3). Values are mean ± std over training seeds; relative L2 errors, lower is better. "Paired" = mean of (ours − original) over matched seeds; "10↓" = ours better on all 10 seeds.

**Data-supported region, r ≤ 3** (most training stars; 95% of the Plummer mass lies within r ≈ 4.4):

| 3,000 steps | original | ours | paired (ours − original) |
|---|---|---|---|
| Potential (gauge-aligned) | 0.0103 ± 0.0025 | 0.0120 ± 0.0027 | +0.0017 (3↓/7↑) |
| Gradient (force) | 0.103 ± 0.016 | 0.104 ± 0.011 | +0.001 (6↓/4↑) |
| Density | 0.114 ± 0.019 | 0.131 ± 0.013 | +0.017 (3↓/7↑) |
| Enclosed mass | 0.092 ± 0.023 | **0.026 ± 0.009** | **−0.066 (10↓/0↑)** |
| Circular speed | 0.034 ± 0.006 | 0.028 ± 0.004 | −0.006 (8↓/2↑) |

At 12,000 steps the two are indistinguishable in this region (enclosed mass 0.023 vs 0.019, 3↓/2↑; every other metric within noise).

**All radii, r ≤ 10** (includes extrapolation beyond most of the data):

| 3,000 steps | original | ours | paired (ours − original) |
|---|---|---|---|
| Potential (gauge-aligned) | 0.070 ± 0.013 | **0.021 ± 0.002** | −0.049 (10↓/0↑) |
| Gradient (force) | 0.126 ± 0.014 | 0.107 ± 0.011 | −0.020 (8↓/2↑) |
| Density | 0.114 ± 0.019 | 0.131 ± 0.013 | +0.017 (3↓/7↑) |
| Enclosed mass | 1.21 ± 0.21 | **0.28 ± 0.03** | −0.93 (10↓/0↑) |
| Circular speed | 0.226 ± 0.032 | **0.069 ± 0.005** | −0.157 (10↓/0↑) |
| Negative-density fraction | 0.025 | 0.055 | +0.030 (0↓/10↑) |

The 12k-step pair shows the same pattern, with smaller gaps (enclosed mass 0.98 vs 0.39, 5↓/0↑).

**What this shows**
- **Main effect:** the Gauss-flux loss fixes the enclosed mass (Gauss's law: R² times the mean radial force). Inside the data it does so at 3k steps; longer training of the original loss closes that gap. Beyond r ≈ 3, the original loss leaves the rotation curve flat and overshoots M(<r) by up to about 270% at r = 10. The flux terms keep it much closer to the truth: circular speed 0.39 vs the true 0.31 at r = 10, against 0.60 for the original. This advantage persists at 12k steps (`comparison_by_arm.png`, lower-left panel).
- **Costs:** density (the Laplacian) is slightly worse with the flux loss (0/5 seeds better at 12k). It also has more negative-density points in the outer region.
- **Shared bias:** at small r, both losses underestimate M(<r) by about 14%. This is consistent with the shallow-potential bias from noisy flow gradients described in the notebook.
- **The notebook checkpoint is collapsed:** gradient, density and enclosed-mass errors are all about 1.0, meaning a flat potential. This is the lr 5e-2 failure mode documented in `gauss_flux/README.md` §2.1, so it is not a fair stand-in for the original method; the `original` group is.
- **Training seeds** set the spread; the evaluator's `--seed` only changes the angular test directions. The `lower` bound in `ours` comes from the true Plummer mass (f_b = 0.3, δ = 0.2), which is a toy-problem prior.

## Folder layout
| Path | Purpose |
|---|---|
| `evaluate.py` | Evaluator CLI and library (`truth`, `evaluate`, `torch_adapter`); the default run scores `original_notebook`, `original`, `ours` (seed 0) |
| `project_models.py` | Loads the team checkpoints as evaluator models (`original`, `ours`, `ours_seed3`, `original_12k`, …) |
| `compare_models.py` | Evaluates every seed of every group; writes aggregated tables, paired differences and figures |
| `results/project_comparison/` | `compare_models.py` output for 0.05 ≤ r ≤ 10 |
| `results/project_comparison_inner_r3/` | `compare_models.py --rmax 3` output |
| `download_upstream.py` | Clones an upstream deep-potential repo into `upstream/` and records its commit |
| `requirements.txt` | NumPy, Matplotlib, PyTorch, SciPy |
| `VALIDATION.md` | Record of the original evaluator validation run |
| `tests/` | Evaluator maths, the PyTorch adapter, and loading of the team checkpoints |
| `upstream/gregreen_commit.txt` | Upstream commit used; `python download_upstream.py --repo gregreen --ref $(cat upstream/gregreen_commit.txt)` recreates the (untracked) `upstream/gregreen/` checkout |

Each comparison folder contains `summary.md`, `summary_by_arm.csv`, `paired_vs_original.csv`, `comparison_by_arm.png/.pdf`, `checkpoints_sha256.json` (hash of every file evaluated) and `per_model/` (the evaluator's standard outputs for every checkpoint).

## Quick start
From the repository root:

```sh
cd Model_Evaluation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python compare_models.py --output results/my_comparison            # all seeds, 0.05 <= r <= 10 (~5 s)
python compare_models.py --rmax 3 --output results/my_inner        # data-supported region only
python compare_models.py --state final --output results/my_final   # last-step weights instead of "best"
python evaluate.py --output results/my_quick_run                   # quick look: seed 0 of each
```
All commands are run from inside `Model_Evaluation/`. Existing result folders are never overwritten. Use a fresh output name for each run.

## Evaluate your model and competing models
Create a module such as `my_model.py` containing a function `predict(x)`. Input: an N-by-3 NumPy position array in physical coordinates. Return a dictionary:
- `potential`: shape (N,)
- `gradient`: shape (N,3), **positive gradient of potential**, not acceleration
- `density`: shape (N,), normally Laplacian(Phi)/(4*pi*G)

Use identical physical units and Plummer parameters for every comparison. The defaults are G=M=a=1. Density here is gravitating mass density, not normalized tracer probability. Include normalization and coordinate transformations inside your model wrapper so the derivatives are physical.

```sh
python evaluate.py --model mine=my_model:predict --model baseline=baseline_model:predict --output results/comparison
```

For a differentiable PyTorch network, use `predict = torch_adapter(model)` after loading your architecture and state dictionary in your module. Import this helper with `from evaluate import torch_adapter`. It computes gradients and Laplacians with autograd in batches. Use smooth activations (e.g. tanh); ReLU second derivatives are generally unsuitable for density recovery. Your module owns checkpoint loading; load only trusted checkpoints and record their hashes. TensorFlow/JAX/analytic models can implement the same NumPy-facing interface.

## Outputs and interpretation
- `comparison.png` / `.pdf`: potential, circular speed, density, radial potential error, Gauss-flux enclosed-mass error, and angular scatter.
- `metrics.csv` / `.json`: MAE, RMSE, relative L2, physical violation fractions.
- `radial_*.csv`: means and 16th/84th angular percentiles; these percentiles are angular spread, **not confidence intervals**.
- `predictions_*.npz`, `evaluation_points.npz`: raw outputs and common test points.
- `run.json`: configuration, versions, model names and point hash.

Potential has an arbitrary additive constant. Both raw and least-squares constant-aligned potential errors are reported; the aligned score does not verify a gauge boundary condition. A named gauge pin would need its own test.

The benchmark uses equal weight across logarithmically spaced radii, with uniform random directions reused at each radius. It is not a tracer-weighted or uniform-volume score and is not asserted to match the paper's sampling. Keep sampling fixed between models. Relative L2 is norm(error)/norm(truth); gradient MAE/RMSE are over vector components. Radial potential error is mean absolute pointwise relative error. Defaults avoid the origin.

Enclosed mass uses R^2 * mean(dPhi/dr) / G, a Monte Carlo Gauss-flux estimate. Circular speed is sqrt(R * mean(dPhi/dr)): for nonspherical models this is a spherical-average diagnostic, not a complete orbit calculation. Negative squared speeds are reported as invalid; their speed summary metrics are null. Negative density and inward-gradient violations are reported, not hidden.

Plummer formulas: Phi=-GM/sqrt(r^2+a^2), grad(Phi)=GM*x/(r^2+a^2)^(3/2), rho=3Ma^2/[4*pi*(r^2+a^2)^(5/2)].

## Obtain and evaluate the original model
```sh
python download_upstream.py --repo gregreen
python download_upstream.py --repo tingyuansen
```
This downloads code and records the commit. It does not invent a pretrained checkpoint or train automatically. Inspect the upstream notebooks and dependencies, identify the paper-matching revision, and locate an author checkpoint or run the upstream training procedure. Then write an adapter using that architecture/checkpoint and run the common evaluator. Preserve upstream licenses. Original checkpoints, upstream evaluation routines, and paper-matched settings must be verified before labeling any result a reproduction. A newly trained model is a rerun, not necessarily the paper's published checkpoint.

## Suggested experiments for your project
Compare original, gauge-only, Gauss-flux-only, and combined boundary losses on identical held-out data and evaluation points. Repeat across independently trained seeds; changing this evaluator's seed only changes angular test points. Compare paired per-training-seed differences and report mean/std across training runs. Record training data size, noise, training seed, loss weights, checkpoint hash, runtime and hardware. Test inner and outer radial domains separately to expose extrapolation errors.

For a five-figure/table course deliverable, use a metric table, potential/error figure, rotation curve figure, density/Gauss-flux figure, and an ablation table across training seeds. The bundled six-panel overview can be split for that presentation.

CBE residuals and normalizing-flow validation require phase-space data and flow derivatives and are not implemented here. Gaia has no known Plummer truth: do not interpret this synthetic score as observational validation. Training-loss curves require actual training logs; no fabricated learning curves are included.
