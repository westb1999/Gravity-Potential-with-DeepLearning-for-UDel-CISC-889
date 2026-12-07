# Gravity-Potential-with-DeepLearning-for-UDel-CISC-889

## References
Green, G. M., Ting, Y.-S., & Kamdar, H. 2023, ApJ, 942, 26, doi: 10.3847/1538-4357/aca3a7
Kalda, T., & Green, G. M. 2025, ApJ, 992, 84, doi: 10.3847/1538-4357/adf8ea

- Paper: https://arxiv.org/abs/2011.04673
- Author implementation: https://github.com/gregreen/deep-potential
- Proposal-linked implementation: https://github.com/tingyuansen/deep-potential
- Proposal-linked notebook: https://github.com/tingyuansen/deep-potential/blob/master/notebooks/plummer_sphere_example.ipynb


This is the README file for the Gravity Potential project for AI 889 at UD. 
The current project proposal can be found here: https://docs.google.com/document/d/1j2TZJyZJMFm-9dnA9_faDacOpKsoXMpMjNPrXYIlgto/edit?usp=sharing.
The final presentation can be found here: https://docs.google.com/presentation/d/1j4AfJTDz6TV4-Y1h_N6e-rDbTaZQu5Hj6FPoQIxWZn0/edit?usp=sharing 

More updates to come.

## Problem
We want to understand, with a few sample points, the gravitational potential of the Milky Way, which can tell us about the distribution of dark matter within our own galaxy and reveal information about past mergers with other galaxies. The European Space Agency’s Gaia survey has recorded the positions of velocities of billions of stars within our galaxy, creating a map of our Milky Way. We want to recover the Milky Way's gravitational potential profile using position and velocity data. The paper “Deep Potential: Recovering the gravitational potential from a snapshot of phase space” (Green et al. 2023) describes a method to do so using an ensemble of normalizing flows to convert the data into a continuous distribution and a feed-forward neural network to solve for the gravitational potential by finding a potential that stabilizes under the collisionless Boltzmann equation. In this paper, we tested the model on the simulated gravitational potential of a Plummer sphere. 

We hope to improve on the original model by introducing additional boundary conditions and applying it to a selection of Gaia survey data. The Gaia survey is a European Space Agency mission focused on measuring the positions of stars within our galaxy as precisely as possible. This level of precision opens up a new understanding of the dynamics of our own galaxy.


## Methods
First, we updated the loss function by introducing more terms. 

## Repository Structure
- [PROJECT_PROPOSAL.md](PROJECT_PROPOSAL.md): Project proposal
- [ESAQuery/](ESAQuery/): Contains code to pull data from the ESA Archive and the instructions for the pulling data from the ESA Database
- [PINN/](PINN/): Includes our updated model for the potential-recovery at [PINN/scripts/potential_torch.py](PINN/scripts/potential_torch.py). This folder contains the scripts for making the flows as well as for the potential neural network under scripts. The folder notebooks includes the Plummer sphere example code from the original Green & Ting 2023 paper at [PINN/notebooks/plummer_sphere_example.ipynb](PINN/notebooks/plummer_sphere_example.ipynb), as well as several images of the generated plots.
- [gauss_flux/](gauss_flux/README.md): Gauss-law flux loss (Youssef El Gharably): Plummer toy and Gaia DR3 results.
- [exterior_positive_reward/](exterior_positive_reward/): Contains the potential script updated to include just the exterior positive reward loss.
- [gaia/](gaia/): Includes the Gaia pipeline code to retrieve Gaia DR4 data selection and to recover the graviational potential using our model
- [weights/](weights/): The weights for the Gaia DR4 potential recovery 
- [Model_Evaluation/](Model_Evaluation/README.md): Scores the team's trained Plummer checkpoints (original loss vs Gauss-flux loss, all seeds) against the analytic Plummer sphere (potential, gradient, density, enclosed mass, circular speed). Results are in [Model_Evaluation/README.md#results](Model_Evaluation/README.md#results). Quick start:

  ```sh
  cd Model_Evaluation
  python -m pip install -r requirements.txt
  python compare_models.py --output results/my_comparison
  python -m unittest discover -s tests
  ```

## Instructions for Reproduction

### To reproduce the toy model from Green & Ting 2023 and run our model
The notebook at [PINN/notebooks/plummer_sphere_example.ipynb](PINN/notebooks/plummer_sphere_example.ipynb) will generate a Plummer sphere model and test our model's ability to recover it. All scripts needed for this notebook are in [PINN/](PINN/). 

### To reproduce the model evaluations
The model evaluation code is in the folder [Model_Evaluation/](Model_Evaluation/). To recover the model evaulation we presented, you can use the following quick start:  
  ```sh
  cd Model_Evaluation
  python -m pip install -r requirements.txt
  python compare_models.py --output results/my_comparison
  python -m unittest discover -s tests
  ```
This will reproduce figures [blah blah]

### To reproduce the gravitational potential recovered from Gaia DR4 data.
The folder [gaia/](gaia/) includes

This will reproduce figures [blah blah]


  
## Results and Discussion
[image 1 goes here]
> Fig 1: 

[image 2 goes here]
> Fig 2: 

[image 3 goes here]
> Fig 3:

[image 4 goes here]
> Fig 4:

[image 5 goes here]
> Fig 5:

