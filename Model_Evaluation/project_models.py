"""Evaluator adapters for the team's trained Plummer potentials.

All models are PhiNN(n_dim=3, n_hidden=3, n_features=128) checkpoints committed to the repo;
nothing here is retrained. Every attribute is a `predict(x)` callable for evaluate.py:

  original            weights/plummer_stable/baseline_..._st3000_..._lr0.003_cl0_seed<k>.pt
                      original Deep Potential loss (stationarity + negative-density penalty)
  ours                weights/plummer_stable/lohi_..._st3000_..._lr0.003_cl0_seed<k>.pt
                      original loss + Gauss-law flux terms with lower+upper mass bounds
  original_12k, ours_12k
                      the same two losses trained for 12,000 steps instead of 3,000
  original_notebook   PINN/notebooks/plummer_sphere_phi.pth, the checkpoint committed with the
                      notebook (original loss, lr 5e-2, 500 epochs)
  <group>_seed<k>     a specific training seed, e.g. ours_seed3 (default seed: the lowest available)

Team files store {'best': state_dict, 'final': state_dict}; 'best' (lowest 50-step mean
stationarity loss, chosen without the truth) is used, as in gauss_flux/README.md.
Training details: weights/README.md and gauss_flux/README.md.

  python evaluate.py --model original=project_models:original --model ours=project_models:ours --output results/x
"""
import hashlib
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEIGHTS = ROOT / 'weights' / 'plummer_stable'
NOTEBOOK_CHECKPOINT = ROOT / 'PINN' / 'notebooks' / 'plummer_sphere_phi.pth'

_CFG = 's1_g1_fb0.3_d0.2_n0_Nall_st{steps}_nd64_lr0.003_cl0'
GROUPS = {   # group -> filename prefix (seed appended)
    'original':     f'baseline_{_CFG.format(steps=3000)}',
    'ours':         f'lohi_{_CFG.format(steps=3000)}',
    'original_12k': f'baseline_{_CFG.format(steps=12000)}',
    'ours_12k':     f'lohi_{_CFG.format(steps=12000)}',
}
DESCRIPTION = {
    'original': 'original loss, 3k steps', 'ours': 'Gauss-flux loss (lohi), 3k steps',
    'original_12k': 'original loss, 12k steps', 'ours_12k': 'Gauss-flux loss (lohi), 12k steps',
    'original_notebook': 'original loss, notebook checkpoint',
}

if str(ROOT / 'PINN' / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'PINN' / 'scripts'))


def available_seeds(group):
    if group == 'original_notebook':
        return [0] if NOTEBOOK_CHECKPOINT.exists() else []
    prefix = GROUPS[group] + '_seed'
    return sorted(int(p.stem[len(prefix):]) for p in WEIGHTS.glob(prefix + '*.pt'))


def checkpoint_path(group, seed=None):
    if group == 'original_notebook':
        return NOTEBOOK_CHECKPOINT
    if group not in GROUPS:
        raise ValueError(f'unknown model {group!r}; choose from {list(GROUPS) + ["original_notebook"]}')
    seeds = available_seeds(group)
    if not seeds:
        raise FileNotFoundError(f'no {GROUPS[group]}_seed*.pt in {WEIGHTS}')
    seed = seeds[0] if seed is None else seed
    path = WEIGHTS / f'{GROUPS[group]}_seed{seed}.pt'
    if not path.exists():
        raise FileNotFoundError(f'{path} missing; available seeds {seeds}')
    return path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def predictor(group, seed=None, state='best'):
    """Load a committed checkpoint (the team's own, trusted files) and wrap it for the evaluator."""
    import torch
    import potential_torch
    from evaluate import torch_adapter
    sd = torch.load(checkpoint_path(group, seed), map_location='cpu', weights_only=True)
    if isinstance(sd, dict) and 'best' in sd:
        sd = sd[state]
    model = potential_torch.PhiNN(n_dim=3, n_hidden=3, n_features=128)
    model.load_state_dict(sd)
    return torch_adapter(model.double())        # float64 derivatives; weights unchanged


def __getattr__(name):
    if name == 'original_notebook' or name in GROUPS:
        return predictor(name)
    group, sep, seed = name.rpartition('_seed')
    if sep and group in GROUPS and seed.isdigit():
        return predictor(group, int(seed))
    raise AttributeError(name)
