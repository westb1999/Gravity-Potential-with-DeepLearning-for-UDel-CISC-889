"""Model-independent Plummer benchmark; independent implementation"""
import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path
import platform
import numpy as np


def truth(x, G=1., mass=1., scale=1.):
    s = np.sum(x*x, axis=1) + scale**2
    return {'potential': -G*mass/s**.5,
            'gradient': G*mass*x/s[:, None]**1.5,
            'density': 3*mass*scale**2/(4*np.pi*s**2.5)}


def analytical(x):
    """Exact Plummer solution; use as `--model truth=evaluate:analytical` for a zero-error reference."""
    return truth(x)


def torch_adapter(model, G=1., batch_size=512):
    """Wrap a differentiable PyTorch scalar potential. Uses model dtype/device.
    Input must be physical coordinates; include any normalization inside model.
    Hessian requires smooth activations. Do not wrap evaluation in no_grad().
    """
    import torch
    model.eval()
    parameter = next(model.parameters())
    def predict(x):
        result = {k: [] for k in ('potential', 'gradient', 'density')}
        with torch.enable_grad():
            for chunk in np.array_split(x, max(1, int(np.ceil(len(x)/batch_size)))):
                q = torch.tensor(chunk, dtype=parameter.dtype, device=parameter.device, requires_grad=True)
                p = model(q).reshape(-1)
                if len(p) != len(q):
                    raise ValueError('Model must return one scalar per position')
                g = torch.autograd.grad(p.sum(), q, create_graph=True)[0]
                lap = torch.zeros_like(p)
                for j in range(3):
                    if g[:, j].requires_grad:
                        h = torch.autograd.grad(g[:, j].sum(), q, retain_graph=True, allow_unused=True)[0]
                        if h is not None:
                            lap = lap + h[:, j]
                for key, val in zip(result, (p, g, lap/(4*np.pi*G))):
                    result[key].append(val.detach().cpu().numpy())
        return {k: np.concatenate(v) for k, v in result.items()}
    return predict


def checked(fn, x):
    out = fn(x)
    shapes = {'potential': (len(x),), 'gradient': (len(x), 3), 'density': (len(x),)}
    for key, shape in shapes.items():
        if key not in out:
            raise ValueError(f'Missing {key}; provide potential, gradient (+grad Phi), density')
        out[key] = np.asarray(out[key], dtype=float)
        if out[key].shape != shape or not np.isfinite(out[key]).all():
            raise ValueError(f'{key} must be finite with shape {shape}')
    return out


def metrics(pred, ref):
    error = pred-ref
    return {'mae': float(np.mean(np.abs(error))),
            'rmse': float(np.sqrt(np.mean(error**2))),
            'relative_l2': float(np.linalg.norm(error)/np.linalg.norm(ref))}


def evaluate(models, output, seed=42, radii_count=64, directions=128, rmin=.05, rmax=10., G=1., mass=1., scale=1.):
    if min(G, mass, scale, rmin) <= 0 or rmax <= rmin or min(radii_count, directions) < 2:
        raise ValueError('Positive units, 0 < rmin < rmax, and at least two radii/directions required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    radii = np.geomspace(rmin, rmax, radii_count)
    unit = rng.normal(size=(directions, 3))
    unit /= np.linalg.norm(unit, axis=1)[:, None]
    x = (radii[:, None, None]*unit[None, :, :]).reshape(-1, 3)
    ref = truth(x, G, mass, scale)
    np.savez_compressed(output/'evaluation_points.npz', positions=x, radii=radii, directions=unit)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    summaries = []
    for name, fn in models.items():
        pred = checked(fn, x)
        # Constant gauge fit removes an unobservable offset; report it separately.
        offset = float(np.mean(ref['potential'] - pred['potential']))
        aligned = pred['potential'] + offset
        radial = np.sum(pred['gradient']*np.tile(unit, (radii_count, 1)), axis=1).reshape(radii_count, directions)
        radial_mean = radial.mean(axis=1)
        vc2 = radii*radial_mean
        vc = np.sqrt(np.maximum(vc2, 0))
        enclosed = radii**2*radial_mean/G
        true_mass = mass*radii**3/(radii**2+scale**2)**1.5
        true_vc = np.sqrt(G*true_mass/radii)
        row = {'model': name, 'gauge_offset_added': offset,
               'negative_density_fraction': float(np.mean(pred['density'] < 0)),
               'negative_radial_force_fraction': float(np.mean(radial < 0)),
               'invalid_circular_speed_shell_fraction': float(np.mean(vc2 < 0))}
        for key, p, t in [('potential_raw', pred['potential'], ref['potential']),
                          ('potential_aligned', aligned, ref['potential']),
                          ('gradient', pred['gradient'], ref['gradient']),
                          ('density', pred['density'], ref['density']),
                          ('enclosed_mass', enclosed, true_mass)]:
            row.update({f'{key}_{k}': v for k, v in metrics(p, t).items()})
        # Negative vc^2 is invalid, not a zero-speed prediction.
        if np.all(vc2 >= 0):
            row.update({f'circular_speed_{k}': v for k, v in metrics(vc, true_vc).items()})
        else:
            row.update({f'circular_speed_{k}': None for k in ('mae', 'rmse', 'relative_l2')})
        summaries.append(row)
        slug = hashlib.sha256(name.encode()).hexdigest()[:12]
        np.savez_compressed(output/f'predictions_{slug}.npz', **pred, aligned_potential=aligned)
        potential = aligned.reshape(radii_count, directions)
        density = pred['density'].reshape(radii_count, directions)
        true_phi = ref['potential'].reshape(radii_count, directions)[:, 0]
        true_rho = ref['density'].reshape(radii_count, directions)[:, 0]
        axes[0,0].plot(radii, potential.mean(axis=1), label=name)
        axes[0,1].plot(radii, np.where(vc2 >= 0, vc, np.nan), label=name)
        axes[0,2].plot(radii, density.mean(axis=1), label=name)
        axes[1,0].plot(radii, np.mean(np.abs((potential-true_phi[:,None])/true_phi[:,None]), axis=1), label=name)
        axes[1,1].plot(radii, (enclosed-true_mass)/true_mass, label=name)
        axes[1,2].plot(radii, np.std(radial, axis=1), label=name)
        with (output/f'radial_{slug}.csv').open('w') as f:
            writer = csv.writer(f)
            writer.writerow(['radius','potential_mean','potential_p16','potential_p84','density_mean','circular_speed','enclosed_mass','radial_gradient_std'])
            writer.writerows(zip(radii, potential.mean(1), np.percentile(potential,16,axis=1), np.percentile(potential,84,axis=1), density.mean(1), np.where(vc2>=0,vc,np.nan), enclosed, radial.std(1)))
    for ax, val in zip(axes[0], (true_phi,true_vc,true_rho)):
        ax.plot(radii,val,'k--',label='Plummer truth')
    labels = ['Gauge-aligned potential','Spherical-average circular speed','Density','Mean absolute relative potential error','Relative enclosed-mass error','Angular radial-gradient scatter']
    for ax,label in zip(axes.flat,labels):
        ax.set(xscale='log', xlabel='Radius', ylabel=label)
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
    fig.savefig(output/'comparison.png', dpi=180)
    fig.savefig(output/'comparison.pdf')
    plt.close(fig)
    (output/'metrics.json').write_text(json.dumps(summaries, indent=2, allow_nan=False))
    with (output/'metrics.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0])); w.writeheader(); w.writerows(summaries)
    config = dict(seed=seed, radii_count=radii_count, directions=directions, rmin=rmin, rmax=rmax, G=G, mass=mass, scale=scale,
                  models=list(models), python=platform.python_version(), numpy=np.__version__,
                  sampling='equal weight per logarithmic radius and uniform angular direction',
                  provenance='independent evaluator; not original paper evaluation code',
                  points_sha256=hashlib.sha256(x.tobytes()).hexdigest())
    (output/'run.json').write_text(json.dumps(config,indent=2))
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', action='append', help='NAME=module:callable; repeat for comparisons (default: original_notebook, original, ours)')
    p.add_argument('--output', default='results/run')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--radii', type=int, default=64)
    p.add_argument('--directions', type=int, default=128)
    p.add_argument('--rmin', type=float, default=.05)
    p.add_argument('--rmax', type=float, default=10.)
    p.add_argument('--G', type=float, default=1.)
    p.add_argument('--mass', type=float, default=1.)
    p.add_argument('--scale', type=float, default=1.)
    a = p.parse_args()
    models = {}
    for spec in a.model or []:
        name, target = spec.split('=',1); module, attr = target.split(':',1)
        if name in models: p.error('Duplicate model name')
        models[name] = getattr(importlib.import_module(module),attr)
    if not models:
        # Default: the project's models (see project_models.py). Seed 0 of each retrained arm;
        # use compare_models.py for the full multi-seed comparison.
        if (a.G,a.mass,a.scale) != (1.,1.,1.): p.error('Project models were trained on the unit Plummer sphere')
        import project_models
        models = {'original_notebook': project_models.original_notebook,
                  'original': project_models.original,
                  'ours': project_models.ours}
    evaluate(models,a.output,a.seed,a.radii,a.directions,a.rmin,a.rmax,a.G,a.mass,a.scale)
    print(f'Results saved to {a.output}')

if __name__ == '__main__': main()
