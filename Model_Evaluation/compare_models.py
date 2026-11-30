#!/usr/bin/env python
"""Evaluate the team's original-loss and Gauss-flux-loss potentials across all training seeds.

  python compare_models.py --output results/project_comparison

Runs evaluate.evaluate() on every checkpoint (same evaluation points for all), then writes:
  per_model/                 the evaluator's standard outputs for every arm x seed
  summary_by_arm.csv         mean / std / min / max across training seeds, per metric
  paired_vs_original.csv     per-seed (ours - original) differences at equal training length; negative = ours better
  summary.md                 the two tables above in Markdown
  comparison_by_arm.png/pdf  radial profiles: median across seeds, band = min..max across seeds
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import project_models as pm
from evaluate import evaluate

METRICS = [  # (column, label); all errors, lower is better
    ('potential_aligned_relative_l2', 'Potential rel. L2 (gauge-aligned)'),
    ('gradient_relative_l2', 'Gradient (force) rel. L2'),
    ('density_relative_l2', 'Density rel. L2'),
    ('enclosed_mass_relative_l2', 'Enclosed mass rel. L2'),
    ('circular_speed_relative_l2', 'Circular speed rel. L2'),
    ('negative_density_fraction', 'Negative-density fraction'),
]
COLLAPSE = 0.9   # gradient rel. L2 above this = essentially flat potential (zero-mass collapse)
# Colour follows the loss (reference categorical palette, dataviz skill); line style encodes training length.
STYLE = {'original': '#257de0', 'ours': '#f47230', 'original_12k': '#257de0', 'ours_12k': '#f47230',
         'original_notebook': '#8a8a8a'}
LINESTYLE = {'original': '-', 'ours': '-', 'original_12k': (0, (1, 1.5)), 'ours_12k': (0, (1, 1.5)),
             'original_notebook': (0, (6, 3))}
LABEL = {'original': 'original loss, 3k steps', 'ours': 'ours (Gauss flux), 3k steps',
         'original_12k': 'original loss, 12k steps', 'ours_12k': 'ours (Gauss flux), 12k steps',
         'original_notebook': 'original, notebook checkpoint'}
PAIRS = [('ours', 'original'), ('ours_12k', 'original_12k')]


def slug(name):
    return hashlib.sha256(name.encode()).hexdigest()[:12]


def load_radial(folder, name):
    with (folder / f'radial_{slug(name)}.csv').open() as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r[k] not in ('', 'nan') else np.nan for r in rows]) for k in rows[0]}


def stats(values):
    v = np.array([x for x in values if x is not None], dtype=float)
    if not len(v):
        return dict(mean=None, std=None, min=None, max=None, n=0)
    return dict(mean=v.mean(), std=v.std(ddof=1) if len(v) > 1 else 0.0, min=v.min(), max=v.max(), n=len(v))


def fmt(x, digits=4):
    return '—' if x is None else f'{x:.{digits}f}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--output', default='results/project_comparison')
    ap.add_argument('--groups', nargs='+', default=list(pm.GROUPS), choices=list(pm.GROUPS))
    ap.add_argument('--no-notebook', action='store_true', help='skip the committed notebook checkpoint')
    ap.add_argument('--state', choices=['best', 'final'], default='best', help='which state dict of each team file')
    ap.add_argument('--rmin', type=float, default=.05, help='inner evaluation radius')
    ap.add_argument('--rmax', type=float, default=10., help='outer evaluation radius (training data: 95%% of mass within r~4.4)')
    a = ap.parse_args()
    out = Path(a.output)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite (choose a new --output)')

    seeds = {g: pm.available_seeds(g) for g in a.groups}
    missing = [g for g, sd in seeds.items() if not sd]
    if missing:
        raise SystemExit(f'no checkpoints for {missing} in {pm.WEIGHTS}')
    models = {}
    if not a.no_notebook:
        models['original_notebook'] = pm.predictor('original_notebook')
    for g in a.groups:
        for sd in seeds[g]:
            models[f'{g}_seed{sd}'] = pm.predictor(g, sd, a.state)
    print(f'evaluating {len(models)} models ...')
    rows = {r['model']: r for r in evaluate(models, out / 'per_model', rmin=a.rmin, rmax=a.rmax)}

    # ---------------- per-group summary across training seeds
    groups = (['original_notebook'] if not a.no_notebook else []) + list(a.groups)
    members = {g: ([g] if g == 'original_notebook' else [f'{g}_seed{sd}' for sd in seeds[g]]) for g in groups}
    summary = []
    for g in groups:
        rec = {'arm': g, 'n_seeds': len(members[g]),
               'collapsed_seeds': sum(rows[m]['gradient_relative_l2'] > COLLAPSE for m in members[g])}
        for col, _ in METRICS:
            for k, v in stats([rows[m][col] for m in members[g]]).items():
                if k != 'n':
                    rec[f'{col}_{k}'] = v
        summary.append(rec)
    with (out / 'summary_by_arm.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)

    # ---------------- paired differences: same seed => same init and minibatch order in the team's training code
    paired = []
    for arm, ref in PAIRS:
        if arm not in a.groups or ref not in a.groups:
            continue
        common = sorted(set(seeds[arm]) & set(seeds[ref]))
        for col, _ in METRICS:
            d = [rows[f'{arm}_seed{sd}'][col] - rows[f'{ref}_seed{sd}'][col] for sd in common
                 if rows[f'{arm}_seed{sd}'][col] is not None and rows[f'{ref}_seed{sd}'][col] is not None]
            st = stats(d)
            paired.append({'arm': arm, 'reference': ref, 'metric': col, 'n_pairs': st['n'], 'mean_diff': st['mean'],
                           'std_diff': st['std'], 'seeds_better': int(sum(x < 0 for x in d)),
                           'seeds_worse': int(sum(x > 0 for x in d))})
    if paired:
        with (out / 'paired_vs_original.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(paired[0])); w.writeheader(); w.writerows(paired)

    # ---------------- markdown
    md = ['# Original vs Gauss-flux Deep Potential: Plummer evaluation', '',
          f'Team checkpoints from `weights/plummer_stable/` (`{a.state}` state), lr 3e-3, no clipping, '
          f'32,768 clean Plummer points. Original = stationarity + negative-density loss; '
          f'ours = original + Gauss-law flux terms with lower and upper mass bounds (`lohi`). '
          f'Evaluation radii {a.rmin:g} ≤ r ≤ {a.rmax:g}.', '',
          f'Seeds per arm: {", ".join(f"{g}={len(members[g])}" for g in groups)}. '
          f'Values are mean ± std across independently trained seeds (lower is better). '
          f'"Collapsed" = gradient rel. L2 > {COLLAPSE} (flat, zero-mass potential).', '',
          '| Arm | Collapsed | ' + ' | '.join(lbl for _, lbl in METRICS) + ' |',
          '|---|---|' + '---|' * len(METRICS)]
    for rec in summary:
        cells = [f'{fmt(rec[f"{c}_mean"])} ± {fmt(rec[f"{c}_std"])}' if rec['n_seeds'] > 1 else fmt(rec[f'{c}_mean'])
                 for c, _ in METRICS]
        md.append(f'| {LABEL[rec["arm"]]} | {rec["collapsed_seeds"]}/{rec["n_seeds"]} | ' + ' | '.join(cells) + ' |')
    if paired:
        md += ['', '## Paired difference: ours − original (same training seed and length)', '',
               'Negative = the Gauss-flux loss reduced the error. "↓/↑" counts seeds where ours was better/worse.', '',
               '| Comparison | ' + ' | '.join(lbl for _, lbl in METRICS) + ' |', '|---|' + '---|' * len(METRICS)]
        for arm, ref in PAIRS:
            cells = []
            for c, _ in METRICS:
                p = next((r for r in paired if r['arm'] == arm and r['metric'] == c), None)
                if p is None:
                    break
                cells.append(f'{fmt(p["mean_diff"])} ± {fmt(p["std_diff"])} ({p["seeds_better"]}↓/{p["seeds_worse"]}↑)')
            if cells:
                md.append(f'| {LABEL[arm]} vs {LABEL[ref]} | ' + ' | '.join(cells) + ' |')
    md += ['', '## Provenance', '',
           f'- Evaluation points: see `per_model/run.json` (sha256 of points recorded there).',
           f'- Notebook checkpoint: `PINN/notebooks/plummer_sphere_phi.pth`, sha256 `{pm.sha256(pm.NOTEBOOK_CHECKPOINT)[:16]}…`.',
           f'- Team checkpoints: `weights/plummer_stable/` (training details in `weights/README.md`); '
           f'sha256 of every file evaluated is in `checkpoints_sha256.json`.']
    (out / 'checkpoints_sha256.json').write_text(json.dumps(
        {m: pm.sha256(pm.checkpoint_path(*(('original_notebook', None) if m == 'original_notebook'
                                           else (m.rsplit('_seed', 1)[0], int(m.rsplit('_seed', 1)[1])))))
         for m in models}, indent=1))
    (out / 'summary.md').write_text('\n'.join(md) + '\n')

    # ---------------- figure: radial profiles, median across seeds with min..max band
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder = out / 'per_model'
    r0 = load_radial(folder, members[groups[0]][0])['radius']
    true_m = r0 ** 3 / (r0 ** 2 + 1) ** 1.5
    truth = {'potential_mean': -1 / np.sqrt(r0 ** 2 + 1), 'circular_speed': np.sqrt(true_m / r0),
             'density_mean': 3 / (4 * np.pi * (r0 ** 2 + 1) ** 2.5), 'enclosed_mass': true_m}
    panels = [('potential_mean', 'Gauge-aligned potential Φ', None), ('circular_speed', 'Circular speed', None),
              ('density_mean', 'Density ρ', 'log'), ('mass_err', 'Relative enclosed-mass error', None),
              ('phi_err', '|Relative potential error|', 'log'), ('bars', 'Summary (mean across seeds)', None)]
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    for g in groups:
        rad = [load_radial(folder, m) for m in members[g]]
        series = {
            'potential_mean': [r['potential_mean'] for r in rad], 'circular_speed': [r['circular_speed'] for r in rad],
            'density_mean': [np.where(r['density_mean'] > 0, r['density_mean'], np.nan) for r in rad],
            'mass_err': [(r['enclosed_mass'] - true_m) / true_m for r in rad],
            'phi_err': [np.abs((r['potential_mean'] - truth['potential_mean']) / truth['potential_mean']) for r in rad]}
        ls = LINESTYLE[g]
        lw = 2.2 if g in ('original', 'ours') else 1.6
        for ax, (key, _, _) in zip(axes.flat[:5], panels[:5]):
            arr = np.array(series[key])
            ax.plot(r0, np.nanmedian(arr, 0), color=STYLE[g], lw=lw, ls=ls, label=LABEL[g])
            if len(arr) > 1:
                ax.fill_between(r0, np.nanmin(arr, 0), np.nanmax(arr, 0), color=STYLE[g], alpha=.12, lw=0)
    for ax, key in zip(axes.flat[:3], ('potential_mean', 'circular_speed', 'density_mean')):
        ax.plot(r0, truth[key], color='#191919', lw=1.4, ls=(0, (4, 3)), label='Plummer truth')
    axes.flat[3].axhline(0, color='#191919', lw=1, ls=(0, (4, 3)))
    for ax, (_, label, yscale) in zip(axes.flat[:5], panels[:5]):
        ax.set(xscale='log', xlabel='Radius r', ylabel=label)
        if yscale:
            ax.set_yscale(yscale)
        ax.grid(alpha=.2, lw=.6)
    axes.flat[0].legend(fontsize=8, frameon=False)
    # bar panel: three headline metrics, grouped by arm
    ax = axes.flat[5]
    keys = [('potential_aligned_relative_l2', 'Φ'), ('gradient_relative_l2', '∇Φ'), ('enclosed_mass_relative_l2', 'M(<r)')]
    width = 0.8 / len(groups)
    for i, rec in enumerate(summary):
        xs = np.arange(len(keys)) + (i - (len(groups) - 1) / 2) * width
        vals = [rec[f'{k}_mean'] or 0 for k, _ in keys]
        errs = [rec[f'{k}_std'] or 0 for k, _ in keys]
        ax.bar(xs, vals, width * .9, yerr=errs, color=STYLE[rec['arm']], label=LABEL[rec['arm']],
               hatch='////' if rec['arm'].endswith('_12k') else None, edgecolor='white', linewidth=0,
               error_kw=dict(lw=.8, capsize=2, ecolor='#666666'))
    ax.set_xticks(range(len(keys)), [f'{lbl} rel. L2' for _, lbl in keys])
    ax.set(ylabel='Relative L2 error (lower is better)')
    ax.grid(axis='y', alpha=.2, lw=.6)
    fig.suptitle(f'Plummer sphere, {a.rmin:g} ≤ r ≤ {a.rmax:g}: original vs Gauss-flux loss (team checkpoints; lines = median across seeds, band = min–max)', fontsize=11)
    fig.savefig(out / 'comparison_by_arm.png', dpi=170)
    fig.savefig(out / 'comparison_by_arm.pdf')
    plt.close(fig)
    print((out / 'summary.md').read_text())
    print(f'Results saved to {out}')


if __name__ == '__main__':
    main()
