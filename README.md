# Gravity-Potential-with-DeepLearning-for-UDel-CISC-889

This is the README file for the Gravity Potential project for AI 889 at UD. 
The current project proposal can be found here: https://docs.google.com/document/d/1j2TZJyZJMFm-9dnA9_faDacOpKsoXMpMjNPrXYIlgto/edit?usp=sharing.
The final presentation can be found here: https://docs.google.com/presentation/d/1j4AfJTDz6TV4-Y1h_N6e-rDbTaZQu5Hj6FPoQIxWZn0/edit?usp=sharing 

More updates to come.

## Problem
[see proposal]

## Methods
First, we updated the loss function by introducing more terms. 

## Repository Structure
- PINN: Contains
- ESA Query: Contains code to pull data from the ESA Archive and the instructions for the pulling data from the ESA Database
- Model_Evaluation: Common evaluator that scores any potential model against the analytic Plummer sphere (see [Model_Evaluation/README.md](Model_Evaluation/README.md))
- PROJECT_PROPOSAL.md: Project proposal

## Instructions for Reproduction
The notebook [notebook name goes here] contains the code to [explain what goes here.] This notebook [creates a plummer sphere model to test the updated loss function against the original]


## Components

- [gauss_flux/](gauss_flux/README.md): Gauss-law flux loss (Youssef El Gharably): Plummer toy and Gaia DR3 results. Gaia pipeline code is in [gaia/](gaia/).
- [Model_Evaluation/](Model_Evaluation/README.md): scores the team's trained Plummer checkpoints (original loss vs Gauss-flux loss, all seeds) against the analytic Plummer sphere (potential, gradient, density, enclosed mass, circular speed). Results are in [Model_Evaluation/README.md#results](Model_Evaluation/README.md#results). Quick start:

  ```sh
  cd Model_Evaluation
  python -m pip install -r requirements.txt
  python compare_models.py --output results/my_comparison
  python -m unittest discover -s tests
  ```
