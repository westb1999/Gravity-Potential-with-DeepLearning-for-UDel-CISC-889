 # Gravity-Potential-with-DeepLearning-for-UDel-CISC-889

This is the README for the Gravity Potential project for CISC 889 (Advanced AI) at the University of Delaware.

- Project proposal: [Google Doc](https://docs.google.com/document/d/1j2TZJyZJMFm-9dnA9_faDacOpKsoXMpMjNPrXYIlgto/edit?usp=sharing) (text copy, without the equations: [PROJECT_PROPOSAL.md](PROJECT_PROPOSAL.md))
- Final presentation: [Google Slides](https://docs.google.com/presentation/d/1j4AfJTDz6TV4-Y1h_N6e-rDbTaZQu5Hj6FPoQIxWZn0/edit?usp=sharing)

**Team:** Athanasios Avgeris, Weston Broussea, Will Branam, Youssef El Gharably, Mathilda Nilsson

## References

- Green, G. M., Ting, Y.-S., & Kamdar, H. 2023, ApJ, 942, 26, doi: [10.3847/1538-4357/aca3a7](https://doi.org/10.3847/1538-4357/aca3a7)
- Kalda, T., & Green, G. M. 2025, ApJ, 992, 84, doi: [10.3847/1538-4357/adf8ea](https://doi.org/10.3847/1538-4357/adf8ea)
- Original workshop version of Deep Potential (NeurIPS 2020 ML4PS): https://arxiv.org/abs/2011.04673
- Author implementation (TensorFlow): https://github.com/gregreen/deep-potential
- Proposal-linked implementation (PyTorch, the base of [PINN/](PINN/)): https://github.com/tingyuansen/deep-potential
- Proposal-linked notebook: https://github.com/tingyuansen/deep-potential/blob/master/notebooks/plummer_sphere_example.ipynb
- Gaia Collaboration (Vallenari, A., et al.) 2023, A&A, 674, A1 (Gaia DR3), as linked in the proposal: https://telbib.eso.org/detail.php?bibcode=2023A%26A...674A...1G
- Bobylev et al. 2026, the "traditional" Milky Way potential models named in the proposal for the Gaia stretch goal: https://arxiv.org/abs/2601.08378

## Problem

We want to understand, with a few sample points, the gravitational potential of the Milky Way, which can tell us about the distribution of dark matter within our own galaxy and reveal information about past mergers with other galaxies. The European Space Agency’s Gaia survey has recorded the positions and velocities of billions of stars within our galaxy, creating a map of our Milky Way. We want to recover the Milky Way's gravitational potential profile using position and velocity data. The paper “Deep Potential: Recovering the gravitational potential from a snapshot of phase space” (Green et al. 2023) describes a method to do so using an ensemble of normalizing flows to convert the data into a continuous distribution and a feed-forward neural network to solve for the gravitational potential by finding a potential that stabilizes under the collisionless Boltzmann equation. That paper tests the method on the simulated gravitational potential of a Plummer sphere.

We hope to improve on the original model by introducing additional boundary conditions and applying it to a selection of Gaia survey data. The Gaia survey is a European Space Agency mission focused on measuring the positions of stars within our galaxy as precisely as possible. This level of precision opens up a new understanding of the dynamics of our own galaxy.

We study whether physical constraints improve recovery of gravitational potential from a snapshot of stellar positions and velocities. The potential traces the Milky Way's mass distribution, including dark matter. Deep Potential (Green et al. 2023) fits normalizing flows to phase-space data, then trains a neural potential whose distribution is approximately stationary under the collisionless Boltzmann equation. We compare the original and constrained losses on a simulated Plummer sphere, then apply the method to local Gaia samples. Gaia has no known ground-truth potential, so its results are assessed with physical diagnostics rather than synthetic error scores.

**Research questions (from the proposal).**

1. Can we recover the gravitational potential from a snapshot of stellar positions and velocities by reproducing Deep Potential?
2. Do additional physical constraints on the loss (a gauge pin, Gauss's law flux, an exterior term) improve on the original network?
3. Stretch goal: can the method recover a physically reasonable potential for the solar neighbourhood from Gaia data?

**Data.**

- *Simulated:* a Plummer sphere ($G = M = a = 1$), sampled from its distribution function ([PINN/scripts/toy_systems.py](PINN/scripts/toy_systems.py)). The analytic potential, density, enclosed mass and circular speed are known, so errors can be measured exactly.
- *Real:* Gaia DR3 stars within 1 kpc of the Sun that have a radial velocity, RUWE < 1.4 and parallax $S/N > 10$ (549,189 stars). We later added the same selection from Gaia DR4 (791,581 stars), which goes beyond the proposal.

**Governing equation.** The collisionless Boltzmann equation for a stationary system, $\frac{\partial f}{\partial t} = \sum_i \left(\frac{\partial\Phi}{\partial q_i} \cdot \frac{\partial f}{\partial p_i} - p_i \cdot \frac{\partial f}{\partial q_i}\right)=0$, together with Poisson's equation, $\nabla^2 \Phi=4\pi G \rho=0$.

**Baseline.** The baseline is the original Deep Potential loss (Green et al. 2023), trained with the same data, seeds and schedule as our constrained losses. All comparisons are paired by seed.

## Methods

The pipeline has two stages, as in Deep Potential:

1. **Distribution function.** An ensemble of normalizing flows is fit to the stars' 6D phase-space coordinates (position *q*, velocity *p*). The ensemble mean gives smooth gradients $\frac{\partial f}{\partial q}$ and $\frac{\partial f}{\partial \rho}$. Code: [PINN/scripts/flow_torch.py](PINN/scripts/flow_torch.py) (toy) and [gaia/gaia_flows.py](gaia/gaia_flows.py) (Gaia).
2. **Potential.** A feed-forward network $\Phi(q)$ (`PhiNN`, 3 hidden layers $\times$ 128 units) is trained so that the flows' distribution is stationary under the collisionless Boltzmann equation. Code: [PINN/scripts/potential_torch.py](PINN/scripts/potential_torch.py), function `get_phi_loss_gradients`.

### Loss function: original and our additions

The **baseline loss in this repository** is the stationarity residual plus a penalty on negative density and a small positive-Laplacian regularizer:

$L = \langle a \sinh|\frac{\partial f}{\partial t}| + \lambda a \sinh(\max(-\nabla^2,0))+a\, \mu\sinh(\max(\nabla^2 \Phi,0)) \rangle$

where $\frac{\partial f}{\partial t} = \sum_i \left(\frac{\partial \Phi}{\partial q_i}\cdot \frac{\partial f}{\partial q_i} -p_i \cdot \frac{\partial f}{\partial q_i} \right)$. The PyTorch implementation defaults to μ = 0.01; the Gauss-flux experiment's stationarity loss instead uses $\mu = 0$.

The proposal suggests three physical constraints. In `get_phi_loss_gradients` all are optional arguments and are **off by default**. The Gaia script [gaia/gaia_phi.py](gaia/gaia_phi.py) has its own switches (`--arm`, `--ext`, `--pin`).

| Proposal term | What it enforces | Code (argument) | Status |
|---|---|---|---|
| Gauge pin (proposal: $\Phi$ on a sphere of radius $R$ equals $\Phi_{ref}$) | Two versions. (a) `potential_torch.py`: penalizes `(Φ + p²)²` at each star. This is a velocity-squared condition, not the proposed pin, and it is false for a Plummer sphere. (b) `gaia_phi.py`: penalizes (mean of $\Phi$ on the sphere $\lvert q \rvert = R$, minus $\Phi_{ref}$)$^2$. This matches the proposal and fixes only $\Phi$'s additive constant | (a) `beta1`; (b) `--pin`, `--pin-ref` | (a) Off by default (`beta1=0`). As committed it crashed at batch sizes other than 3 ([gauss_flux/gauge_pin_check.py](gauss_flux/gauge_pin_check.py)), and it has no trained results. (b) Trained on Gaia DR4 only, inside the combined "new" loss (below). It was not ablated on its own. |
| Gauss's law flux | $M_{enc}(<R) = R^2 \langle \partial\Phi/\partial n \rangle / G$ on Monte Carlo spheres; hinges for non-decreasing mass, positive mass, mass $\geq$ baryonic lower bound, optional upper bound | `make_flux_term(...)`, `flux=`, `w_flux=`; core in [gauss_flux/gauss_flux.py](gauss_flux/gauss_flux.py); `gaia_phi.py --arm` | Implemented, trained (Plummer: 300 + 560 runs; Gaia DR3 and DR4) and evaluated. |
| Exterior reward; implemented as an exterior vacuum penalty | Penalizes $\langle \mathrm{asinh} \lvert \nabla^2 \Phi \rvert \rangle$ at sampled points outside a chosen radius R (Gaia: shell R to 2R, with R = 99th-percentile stellar radius) | `make_exterior_term(R)` or `exterior='auto'`, `mu_ext=`; `gaia_phi.py --ext`; JAX version in [exterior_positive_reward/potential.py](exterior_positive_reward/potential.py) | Off by default in `potential_torch.py`. Not trained on the Plummer sphere. On Gaia DR4 it was trained only inside the combined "new" loss and was not ablated on its own. The vacuum assumption is a modeling choice for a bounded toy system, not a claim that the Milky Way has no exterior mass. |

On Gaia DR4, the **"new" loss** combines the Gauss flux (`lohi`, M_bar ≤ M_enc ≤ 1.3 or 1.6·M_bar), the exterior penalty (weight 1) and the mean gauge pin (weight 1, Φ_ref = 0). It is compared with the **"old"** original loss for 30 to 120 epochs of potential training (72 fits; [gaia/DR4_RESULTS.md](gaia/DR4_RESULTS.md)).

The implementation and evaluation differ from parts of the proposal:

- **Metrics.** The proposal planned MAE (or Huber) error. The evaluator ([Model_Evaluation/](Model_Evaluation/README.md)) reports relative L2 error against the analytic Plummer sphere for the potential, force, density, enclosed mass and circular speed.
- **Gaia comparison.** The proposal's stretch goal compares the Gaia potential with the traditional models of Bobylev et al. (2026). That comparison was not done. Instead, the repository checks Gaia potentials against a baryon model ([gaia/baryon_model.py](gaia/baryon_model.py)) and literature values for the local density $(\rho=0.10 M_\odot/pc^3)$ and the surface density within 1 kpc $(\Sigma = 70M_\odot/pc^2)$. The code has no direct comparison with Bobylev et al. or with Kalda & Green (2025), the Deep Potential application to Gaia.
- **Plummer baseline.** The proposal compares our Plummer results with those of Green et al. (2023). We retrained the original loss ourselves, with the same data and seeds, and did not reuse the paper's reported numbers. At the repository's default learning rate (5e-2), about 90% of original-loss runs collapsed to a zero-mass potential, and so did the committed notebook checkpoint. All reported baselines therefore use the stable setting (lr 3e-3, best checkpoint), so that the flux loss is not compared against a broken baseline ([gauss_flux/README.md §2.1](gauss_flux/README.md)).
- **Data and scope.** Gaia DR4 data and the DR3-vs-DR4 comparison were added beyond the proposal.

## Results and Discussion

![Plummer sphere: original vs Gauss-flux loss](Model_Evaluation/results/project_comparison/comparison_by_arm.png)
> **Fig 1:** True vs recovered Plummer sphere (0.05 $\leq$ r $\geq$ 10). Lines are the median over seeds, and bands show the min–max range. Panels: top row, gauge-aligned potential, circular speed (rotation curve) and density; bottom row, relative enclosed-mass error, relative potential error, and relative L2 error per arm. The original loss (blue) and the Gauss-flux loss (orange) are trained for 3k steps (solid) and 12k steps (dotted); the dashed black line is the analytic truth. Inside the data both fits match the truth. Beyond r ≈ 3, the original loss keeps the rotation curve flat and overshoots M(<r) by up to about 270%, while the flux loss stays much closer. The grey dashed line is the committed notebook checkpoint, which collapsed to a zero-mass potential. Made by `Model_Evaluation/compare_models.py`.

![Plummer, stable baseline: paired differences vs baseline](gauss_flux/figures/stable_paired.png)
> **Fig 2:** Clean Plummer data with a stable baseline (300 runs, 10 seeds per cell). The plot shows the change in potential RMS error relative to the original loss, by learning rate, for three flux variants: `geom` (non-decreasing and positive mass), `lower` (mass ≥ lower bound) and `lohi` (lower and upper bounds). Error bars are 95% bootstrap confidence intervals, and points below zero mean the flux loss is better. On clean data the flux loss mostly does not help. Only `lohi` at lr = 3e-3 is clearly better. Made by `gauss_flux/fig_s.py`.

![Plummer under gradient noise: paired differences vs baseline](gauss_flux/figures/noise_paired.png)
> **Fig 3:** The same comparison with noise σ added to the flow gradients (560 runs, 10 seeds, lr = 3e-3). Left: change in potential RMS error. Right: change in enclosed-mass error. Below zero means the flux loss is better. As the noise grows, `lohi` and `lower` reduce both errors, which makes the flux loss most useful in the noisy-gradient regime that Gaia flows are in. Made by `gauss_flux/fig_n.py`.

![Gaia DR3: local density and enclosed mass relative to baryons, by arm](gauss_flux/figures/gaia_physical.png)
> **Fig 4:** Gaia DR3 potentials (3 seeds per arm). Left: enclosed mass relative to the baryon model in spheres around the Sun (≥ 1 is physical). Middle: local density at the Sun (literature $\approx 0.10 M_\odot/pc^3$ ). Right: surface density within 1 kpc (literature $\approx 70M_\odot/pc^2$). The original loss (baseline) recovers less mass than the baryons alone and about a third of the literature density. The flux arms with a baryonic lower bound bring the density to 0.10–0.12, but no arm gets $\Sigma(<1\mathrm{kpc})$ right. Made by `gaia/fig_gaia.py`.

![Gaia DR4: old vs new loss across training length](gaia/figures/phi_sweep_old_vs_new_1_physical.png)
> **Fig 5:** Gaia DR4, old (original) loss vs new loss (Gauss flux `lohi` + exterior penalty + gauge pin), for 30 to 120 epochs of potential training. Values are mean ± sd over 3 seeds; solid lines use the 30-epoch flows and dashed lines the 60-epoch flows. The new loss reaches a physical enclosed mass and a local density near the literature value from 30 epochs, with small seed scatter. The old loss approaches that density only with longer training. Both miss $\Sigma(<1\mathrm{kpc})$, in opposite directions. Made by `gaia/compare_phi_sweep.py`.

### Main results

From [Model_Evaluation/results/project_comparison/summary.md](Model_Evaluation/results/project_comparison/summary.md) (10 seeds per arm, 3,000 steps, mean ± std, lower is better):

| Metric (rel. L2) | Original loss | Original + Gauss flux |
|---|---|---|
| Potential (gauge-aligned) | 0.070 ± 0.013 | 0.021 ± 0.002 |
| Gradient (force) | 0.126 ± 0.014 | 0.107 ± 0.011 |
| Enclosed mass | 1.21 ± 0.21 | 0.28 ± 0.03 |
| Circular speed | 0.226 ± 0.032 | 0.069 ± 0.005 |
| Density | 0.114 ± 0.019 | 0.131 ± 0.013 |
| Negative-density fraction | 0.025 ± 0.003 | 0.055 ± 0.007 |

On this evaluation grid (0.05 ≤ r ≤ 10), flux improves potential, force, enclosed mass and circular speed, but density error and the negative-density fraction increase. Much of the outer-radius gain is extrapolation beyond the data-supported region. In the separate stable-grid experiment, a tuned baseline performs similarly on clean data; the strongest flux gains appear with noisy flow gradients ([gauss_flux/README.md](gauss_flux/README.md), [gauss_flux/RESULTS.md](gauss_flux/RESULTS.md)). Gaia diagnostics are reported in [gauss_flux/README.md](gauss_flux/README.md) (DR3) and [gaia/DR4_RESULTS.md](gaia/DR4_RESULTS.md) (DR4 vs DR3); these are qualitative checks, not Milky Way mass measurements.

**Gaia (DR4, 30-epoch flows, best checkpoint, mean ± sd over 3 seeds; literature ρ ≈ 0.10 M☉/pc³, Σ(<1 kpc) ≈ 70 M☉/pc²):**

| Loss | Potential training | ρ_sun [M☉/pc³] | Σ(<1 kpc) [M☉/pc²] |
|---|---|---|---|
| old (original) | 30 epochs | 0.039 ± 0.015 | 38 ± 27 |
| old (original) | 120 epochs | 0.080 ± 0.003 | 114 ± 2 |
| new, M_enc ≤ 1.3·M_bar | 30 epochs | 0.105 ± 0.006 | 7.7 ± 3.0 |
| new, M_enc ≤ 1.6·M_bar | 30 epochs | 0.118 ± 0.013 | 14.6 ± 1.2 |

The new loss reaches a local density near the literature value from 30 epochs, with small seed scatter. It also keeps the enclosed mass above the baryonic mass at every radius. The old loss approaches the literature density only with longer training and has much larger seed scatter. Both get Σ(<1 kpc) wrong, in opposite directions: the old loss overshoots and the new loss undershoots badly. The exterior penalty and the pin lowered Σ further than the flux loss alone did. DR4 reproduces the DR3 results but does not improve them, because flow-to-flow noise in the gradients is unchanged (0.43 relative scatter in both).

### Limitations

- The extra constraints were not ablated one at a time on Gaia, and the exterior penalty and pin were not trained on the Plummer sphere. Their individual effects are therefore unknown.
- The Plummer gains are largest outside the data (r > 3). On clean data, a stable, longer-trained baseline mostly closes the gap. The flux loss helps most when the flow gradients are noisy.
- The Gauss flux on Gaia relies on a baryon model and an assumed mass cap (1.3 or 1.6·M_bar). These are priors, not measurements, and they largely set the recovered local density.
- The flux loss slightly raises density error and the negative-density fraction on the Plummer sphere, and costs a little stationarity fit on Gaia.
- Only 3 seeds were run per Gaia configuration, and the sample covers stars within 1 kpc of the Sun. It says nothing about the global Milky Way potential or dark-matter halo.

### Deliverables and figures

| Proposal deliverable | Where |
|---|---|
| Code repository | This repository |
| Loss plots | [gauss_flux/figures/fig1_loss.png](gauss_flux/figures/fig1_loss.png), [PINN/notebooks/loss.png](PINN/notebooks/loss.png), [gaia/figures/phi_sweep_old_vs_new_3_loss_and_seeds.png](gaia/figures/phi_sweep_old_vs_new_3_loss_and_seeds.png) |
| True vs recovered Plummer potential | [Model_Evaluation/results/project_comparison/comparison_by_arm.png](Model_Evaluation/results/project_comparison/comparison_by_arm.png), [PINN/notebooks/phi_rho.png](PINN/notebooks/phi_rho.png) |
| Rotation curve (circular speed vs radius) | Fig 1, top-middle panel ([comparison_by_arm.png](Model_Evaluation/results/project_comparison/comparison_by_arm.png)) |
| Enclosed mass and ablation across seeds | [gauss_flux/figures/fig2_enclosed_mass.png](gauss_flux/figures/fig2_enclosed_mass.png), [gauss_flux/figures/fig3_robustness.png](gauss_flux/figures/fig3_robustness.png), [Table 1](gauss_flux/figures/table1_ablation.md) |
| Bonus: Milky Way potential from Gaia | [gauss_flux/figures/gaia_physical.png](gauss_flux/figures/gaia_physical.png), [gaia/figures/phi_sweep_old_vs_new_1_physical.png](gaia/figures/phi_sweep_old_vs_new_1_physical.png). These are compared with a baryon model and literature values, not with traditional potential models (see above). |

## Repository Structure

| Path | Contents | Docs |
|---|---|---|
| [PINN/](PINN/) | PyTorch Deep Potential (from tingyuansen/deep-potential) with our loss terms added. Includes our updated potential-recovery model at [PINN/scripts/potential_torch.py](PINN/scripts/potential_torch.py), plus the scripts for making the flows and for the potential network under `scripts/`. `notebooks/` holds the Plummer sphere example from the original Green et al. (2023) work and images of the generated plots | — |
| [PINN/scripts/potential_torch.py](PINN/scripts/potential_torch.py) | `PhiNN` potential network and the loss (`get_phi_loss_gradients`) with the flux, gauge and exterior-vacuum terms | in-file docstrings |
| [PINN/scripts/flow_torch.py](PINN/scripts/flow_torch.py) | Normalizing flows for the distribution function | — |
| [PINN/scripts/toy_systems.py](PINN/scripts/toy_systems.py) | Plummer sphere (density, potential, distribution-function sampling) | — |
| [PINN/scripts/make_ensemble_normalizing_flow_plummer.py](PINN/scripts/make_ensemble_normalizing_flow_plummer.py) | Trains a flow ensemble on Plummer samples | — |
| [PINN/notebooks/plummer_sphere_example.ipynb](PINN/notebooks/plummer_sphere_example.ipynb) | Original-loss walkthrough: Plummer mock data, flow ensemble, potential fit; writes `plummer_sphere_phi.pth` and the figures beside it | — |
| [PINN/plummer_flow/](PINN/plummer_flow/) | 4 pretrained Plummer flows used by the notebook and the toy experiments | — |
| [gauss_flux/](gauss_flux/) | Gauss-law flux loss (Youssef El Gharably): Plummer toy and Gaia DR3 results, Plummer experiment grids (stable and noise), analysis and figures, Slurm scripts | [README](gauss_flux/README.md), [RESULTS](gauss_flux/RESULTS.md), [Table 1](gauss_flux/figures/table1_ablation.md) |
| [gauss_flux/sbatch/](gauss_flux/sbatch/) | Expanse (SDSC) Slurm jobs for the grids and the Gaia flows | [ENV_SETUP](gauss_flux/sbatch/ENV_SETUP.md) |
| [gaia/](gaia/) | Gaia pipeline code to retrieve the Gaia DR3 and DR4 data selections and recover the gravitational potential with our model: download, flows, potentials (with `--ext`/`--pin` switches), baryon model, cylinder and cone diagnostics, DR3 vs DR4 comparison, old-vs-new loss sweep | [DR4_DATA](gaia/DR4_DATA.md), [DR4_RESULTS](gaia/DR4_RESULTS.md) |
| [ESAQuery/](ESAQuery/) | Code and instructions for pulling data from the ESA Gaia Archive: basic ADQL example, random cone samples for training, physical tests of a Gaia-trained potential | Usage is in the scripts' docstrings |
| [exterior_positive_reward/](exterior_positive_reward/) | The potential script updated to include just the exterior positive reward loss (a JAX/Equinox version with the exterior vacuum penalty; needs `jax`, `equinox`, `e3nn_jax`, `optax`, and a `utils` module that is not in this repo) | — |
| [Model_Evaluation/](Model_Evaluation/) | Independent evaluator: scores the team's trained Plummer checkpoints (original loss vs Gauss-flux loss, all seeds) against the analytic Plummer sphere (potential, gradient, density, enclosed mass, circular speed). Results: [Model_Evaluation/README.md#results](Model_Evaluation/README.md#results) | [README](Model_Evaluation/README.md), [VALIDATION](Model_Evaluation/VALIDATION.md) |
| [weights/](weights/) | All trained models, including the weights for the Gaia DR4 potential recovery: Plummer potentials (`plummer_stable/`, `plummer_noise/`), Gaia DR3 and DR4 flows (30 and 60 epochs) and potentials, including the DR4 old-vs-new sweep | [README](weights/README.md) |
| [PROJECT_PROPOSAL.md](PROJECT_PROPOSAL.md) | Text copy of the project proposal | — |

## Instructions for Reproduction

### Quick start

#### To reproduce the toy model from Green et al. 2023 and run our model
The notebook at [PINN/notebooks/plummer_sphere_example.ipynb](PINN/notebooks/plummer_sphere_example.ipynb) generates a Plummer sphere model and tests how well the potential network recovers it, using the original loss. All scripts needed for this notebook are in [PINN/](PINN/). To train with our added loss terms, see step 2 below.

#### To reproduce the model evaluations
The model evaluation code is in the folder [Model_Evaluation/](Model_Evaluation/). To reproduce the model evaluation we presented, use the following quick start:
  ```sh
  cd Model_Evaluation
  python -m pip install -r requirements.txt
  python compare_models.py --output results/my_comparison
  python -m unittest discover -s tests
  ```
This reproduces Figure 1 and the Plummer metric table under [Main results](#main-results), using the committed checkpoints in `weights/plummer_stable/`. Figures 2 and 3 come from the Gauss-flux grids (`gauss_flux/fig_s.py` and `gauss_flux/fig_n.py`; see step 2).

#### To reproduce the gravitational potential recovered from Gaia DR4 data
The folder [gaia/](gaia/) includes the scripts to download the Gaia selection (`gaia_fetch.py`; for DR4, follow [gaia/DR4_DATA.md](gaia/DR4_DATA.md)), train the flow ensemble (`gaia_flows.py`), fit the potential with the original or constrained loss (`gaia_phi.py`), and run the diagnostics and figures (`cyl_diag.py`, `cone_diag.py`, `fig_gaia.py`, `compare_phi_dr3_dr4.py`, `compare_phi_sweep.py`). The trained flows and potentials are in [weights/](weights/README.md), so the figures can be remade without retraining. This reproduces Figure 4 (`fig_gaia.py`, DR3) and Figure 5 (`compare_phi_sweep.py`, DR4). The full commands are in steps 4 and 5.

### Detailed steps

Run all commands from the repository root unless a step says `cd`. Steps 1–3 run on a laptop CPU. Steps 4–5 need a GPU/CPU cluster for the flows (the team used Expanse).

#### 0. Environment

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r Model_Evaluation/requirements.txt   # numpy, matplotlib, torch, scipy
python -m pip install pandas requests jupyter                # Gaia download and notebook
python -m pip install astroquery                             # ESAQuery only
```

#### 1. Original model on the Plummer sphere (baseline)

[PINN/notebooks/plummer_sphere_example.ipynb](PINN/notebooks/plummer_sphere_example.ipynb) reproduces the original Deep Potential on a Plummer sphere: it draws mock stars, trains a flow ensemble (4 flows here; the paper used 960), fits `PhiNN` with the original loss (λ = 2), and saves `plummer_sphere_phi.pth` and the plots in `PINN/notebooks/`.

```sh
cd PINN/notebooks
jupyter notebook plummer_sphere_example.ipynb
```

#### 2. Train the original and modified losses on the Plummer sphere

The Gauss-flux experiments train many potentials with the same seeds, with and without the flux term. The 300 trained models are already in [weights/plummer_stable/](weights/README.md), so you can skip to step 3.

The training data (32,768 Plummer points with flow-ensemble gradients) is built once into `gauss_flux/plummer_data_cache.pt`, which is not committed. Building it needs 16 pretrained Plummer flows. `PINN/plummer_flow/` has only 4, so download the proposal-linked upstream repository and check that its `plummer_flow/` contains the required checkpoints:

```sh
cd Model_Evaluation && python download_upstream.py --repo tingyuansen && cd ..   # -> Model_Evaluation/upstream/tingyuansen/
cd gauss_flux
CISC889_REPO=../Model_Evaluation/upstream/tingyuansen python -c "import ablation_s as A; A.build_dataset()"
```

Then:

```sh
python test_gauss_flux.py                                   # unit tests for the flux loss
python run_experiment_s.py --smoke --outdir /tmp/smoke       # plumbing check, a few steps
python make_grid_s.py                                       # writes grid_s.tsv (one row = one model)
python run_experiment_s.py --grid grid_s.tsv --task-id 0 --outdir results_s   # one model; loop over task ids
```

On Expanse, the whole grid runs as a Slurm array: `sbatch gauss_flux/sbatch/run_grid_s.sbatch` (see [ENV_SETUP.md](gauss_flux/sbatch/ENV_SETUP.md)). Analysis and figures: `cd results_s && python ../analyze_s.py`, then `python fig_s.py results_s` from `gauss_flux/`. The noise grid (560 models, in [weights/plummer_noise/](weights/README.md)) uses `make_grid_n.py`, `analyze_n.py` and `fig_n.py`, with the same `run_experiment_s.py` on `grid_n.tsv` (Slurm: `gauss_flux/sbatch/run_grid_n.sbatch`). Details: [gauss_flux/README.md §6](gauss_flux/README.md).

To train with the other new terms, pass them to the loss in your own training loop, as in [gauss_flux/README.md](gauss_flux/README.md) ("Using the flux loss in the main training code"):

```python
import potential_torch as P
flux = P.make_flux_term(centers, radii, M_lower=lo, M_upper=hi)   # Gauss's law
ext  = P.make_exterior_term(P.exterior_radius_from_data(q_train))  # exterior vacuum penalty
loss, _ = P.get_phi_loss_gradients(phi, params, q, p, df_dq=dq, df_dp=dp,
                                   lam=lam, mu=mu, flux=flux, w_flux=1.0,
                                   exterior=ext, mu_ext=1.0)
```

#### 3. Evaluate against the analytic Plummer sphere

```sh
cd Model_Evaluation
python -m unittest discover -s tests
python compare_models.py --output results/my_comparison            # all seeds, 0.05 <= r <= 10
python compare_models.py --rmax 3 --output results/my_inner        # data-supported region only
```

The output folder must not exist yet. The committed results are in `results/project_comparison/` and `results/project_comparison_inner_r3/`. To evaluate new checkpoints (for example, ones trained with the exterior vacuum penalty), add them as a group in [Model_Evaluation/project_models.py](Model_Evaluation/project_models.py); see [Model_Evaluation/README.md](Model_Evaluation/README.md).

#### 4. Gaia DR3

```sh
cd gaia
python gaia_fetch.py --dmax 1.0 --limit 550000 --out gaia_6d.npz     # RV present, RUWE < 1.4, parallax S/N > 10, d < 1 kpc
python gaia_flows.py --data gaia_6d.npz --flow-id 0 --epochs 30 --outdir flows   # repeat for flow ids 0-15
python gaia_phi.py --flows flows --arm baseline --seed 0             # also: --arm lower / monopos / lohi, seeds 0-2
python cyl_diag.py
python cone_diag.py
python fig_gaia.py
python fig_geom.py
```

The 16 flows were trained on Expanse with [gauss_flux/sbatch/run_gaia_flows.sbatch](gauss_flux/sbatch/run_gaia_flows.sbatch). The trained flows and potentials are in [weights/gaia_flows/](weights/README.md) and [weights/gaia_phi/](weights/README.md). From the repository root, run physical checks of a trained potential with `python ESAQuery/test_gaia_phi.py --model weights/gaia_phi/baseline_bs1_w1_lr0.003_st3000_seed0.pt --npz gaia/gaia_6d.npz` after downloading the Gaia data (see the script's docstring). The `--limit` setting targets a sample near the documented 549,189 stars; a fresh archive query can yield a different count.

#### 5. Gaia DR4

Follow [gaia/DR4_DATA.md](gaia/DR4_DATA.md) (ADQL download, conversion, flow training on Expanse, potential training). Compare with DR3 using `gaia/compare_flows_dr3_dr4.py` and `gaia/compare_phi_dr3_dr4.py`; results are in [gaia/DR4_RESULTS.md](gaia/DR4_RESULTS.md). Trained models: [weights/gaia_flows_dr4/](weights/README.md) and [weights/gaia_phi_dr4/](weights/README.md).

Old-vs-new loss sweep (original loss vs flux + exterior penalty + gauge pin, 30 to 120 epochs, seeds 0-2). One fit from `gaia/`:

```sh
python gaia_phi.py --flows flows_dr4 --outdir phi_sweep --arm lohi --hi-scale 1.3 --ext 1 --pin 1 --steps 12000 --seed 0   # new loss
python gaia_phi.py --flows flows_dr4 --outdir phi_sweep --arm baseline --steps 12000 --seed 0                               # old loss
python compare_phi_sweep.py --a phi_sweep --b phi_sweep_e60 --out figures   # needs results from both flow sets
```

The full sweep ran on Expanse with [gauss_flux/sbatch/run_gaia_phi_sweep.sbatch](gauss_flux/sbatch/run_gaia_phi_sweep.sbatch). Its 72 trained potentials are in [weights/gaia_phi_dr4_sweep/](weights/README.md), and the 60-epoch flows are in `weights/gaia_flows_dr4_e60/`.


