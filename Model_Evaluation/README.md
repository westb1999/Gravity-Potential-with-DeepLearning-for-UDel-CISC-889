# Model_Evaluation — Plummer-sphere model evaluator

## Status and scientific scope
This is a working **independent Plummer evaluation scaffold**, not a reproduction of the original paper's evaluation code. The `gregreen/deep-potential` source has been downloaded to `upstream/gregreen/` (commit recorded in `upstream/gregreen_commit.txt`), but no original neural model has been trained or evaluated with this tool yet. Bundled results are explicitly labeled analytic sanity checks and a deliberately perturbed analytic demonstration. To score the team's trained models (e.g. checkpoints under `../PINN/`), write an adapter as described below.

References to inspect before claiming reproduction:
- Paper: https://arxiv.org/abs/2011.04673
- Author implementation: https://github.com/gregreen/deep-potential
- Proposal-linked implementation: https://github.com/tingyuansen/deep-potential
- Proposal-linked notebook: https://github.com/tingyuansen/deep-potential/blob/master/notebooks/plummer_sphere_example.ipynb

## Folder layout
| Path | Purpose |
|---|---|
| `evaluate.py` | Evaluator CLI and library (`truth`, `evaluate`, `torch_adapter`) |
| `download_upstream.py` | Clones an upstream deep-potential repo into `upstream/` and records its commit |
| `requirements.txt` | NumPy + Matplotlib (PyTorch optional) |
| `VALIDATION.md` | Record of the validation run |
| `tests/test_evaluate.py` | Analytic gradient, gauge invariance, Gauss-flux mass, nonfinite rejection |
| `tests/test_torch_adapter.py` | Autograd gradient/density check for `torch_adapter` |
| `results/analytic_demo/` | Reference demo output (Python 3.13, NumPy 2.2) |
| `results/analytic_demo_rerun_01/`, `_02/` | Reruns of the same demo (NumPy 2.5) |
| `results/analytic_demo_py39_numpy20/` | Same demo on Python 3.9 / NumPy 2.0 |
| `upstream/gregreen/` | Upstream source checkout (commit in `upstream/gregreen_commit.txt`) |

All bundled result folders use the default configuration (seed 42) and identical evaluation points; they differ only in library versions.

## Quick start
From the repository root:

```sh
cd Model_Evaluation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluate.py --output results/my_demo
python -m unittest discover -s tests
```
All commands below are run from inside `Model_Evaluation/`. PyTorch is optional; without it `tests/test_torch_adapter.py` is skipped (`pip install torch` to run it).
Existing result folders are never overwritten. Use a fresh output name for each run.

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
