#!/usr/bin/env python
"""
Test a Gaia-trained potential (a .pt written by gaia_phi.py) on a subset of Gaia DR3 (ESA) stars.

There is no true Milky Way potential to compare against, so the tests are physical checks evaluated at the
subset's star positions, with the baryon model and literature values as references:

  1. Poisson density   rho = lap(Phi) / 4 pi G at every star, compared with the baryon model rho_bar there.
                       A physical potential has rho > 0 and rho >= rho_bar (dark matter cannot be negative).
  2. Gauss-law spheres M_enc(<R) from the flux through spheres centred on random subset stars, compared with
                       M_bar of the baryon model (same check as gaia_phi.py, but at many centres, not just the Sun).
  3. Circular speed    v_c = sqrt(R * a_R) from the radial force at stars near the midplane, compared with
                       the literature v_c(R0) ~ 229 km/s (Eilers et al. 2019).
  4. Local density     rho(Sun), compared with the literature total rho ~ 0.10 Msun/pc^3 (McKee et al. 2015).
  5. (optional) Stationarity  with --flows: the residual |{H,f}| of the trained potential vs a flat potential,
                       on the stars stored in the flow ensemble. These are the training stars, so this is
                       a goodness-of-fit check, not a held-out test (gaia_flows.py saves gradients, not the flows).

Model conventions (same as gaia_phi.py): input q' = q_galactocentric - C [kpc], C = (-8.122, 0, 0.0208) (the Sun),
Phi in units of V^2 = (100 km/s)^2, network = potential_torch.PhiNN(3, 3, 128).

Getting the Gaia subset (pick one):
  --npz gaia_6d.npz      output of gaia_fetch.py (Galactocentric q [kpc], p [km/s])
  --csv export.csv       CSV with ra, dec, parallax
  --query                ADQL query on a TAP server (default: ARI Heidelberg mirror, as in Testign.py)
  --n 20000              random subset size

Examples:
  python test_gaia_phi.py --model phi_results/lohi_hi1.3_bs1_w1_lr0.003_st3000_pr0.6_seed0.pt --npz gaia_6d.npz
  python test_gaia_phi.py --model phi_results/baseline_bs1_w1_lr0.003_st3000_seed0.pt --query --n 20000 --flows flows
  python test_gaia_phi.py --model a.pt --model b.pt --npz gaia_6d.npz      # several models, same stars
"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / 'gauss_flux')); sys.path.insert(0, str(REPO / 'PINN' / 'scripts'))
import baryon_model                       # noqa: E402  (gaia/baryon_model.py)
from gauss_flux import enclosed_mass      # noqa: E402  (gauss_flux/gauss_flux.py)
import potential_torch                    # noqa: E402  (PINN/scripts/potential_torch.py)

L, V, GK = 1.0, 100.0, 4.30091e-6         # kpc, km/s, G [kpc (km/s)^2 / Msun]
Gs = GK / (L * V ** 2)                    # G in model units: M_enc comes out in Msun
C = np.array([-8.122, 0.0, 0.0208])      # Sun, Galactocentric kpc
VC_LIT, RHO_LIT = 229.0, 0.10             # km/s at R0 (Eilers+2019); Msun/pc^3 (McKee+2015)


# ------------------------------------------------------------------------------------------- Gaia subset
def icrs_to_galactocentric(ra_deg, dec_deg, parallax_mas):
    """Positions only; same conversion and solar frame as gaia_fetch.py."""
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    d = 1.0 / parallax_mas
    A = np.array([[-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],    # ICRS -> Galactic
                  [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
                  [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669]])
    xg = (np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], 1) * d[:, None]) @ A.T
    R0, zsun = 8.122, 0.0208
    th = np.arcsin(zsun / R0)
    Rot = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    return xg @ Rot.T + np.array([-R0 * np.cos(th), 0.0, zsun])


def load_subset(a):
    if a.npz:
        q, src = np.load(a.npz)['q'], f'npz {a.npz}'
    else:
        import pandas as pd
        if a.csv:
            t, src = pd.read_csv(a.csv), f'csv {a.csv}'
        else:
            from astroquery.utils.tap.core import TapPlus
            adql = (f"SELECT TOP {a.query_top} source_id, ra, dec, parallax FROM gaiadr3.gaia_source "
                    f"WHERE parallax_over_error > 10 AND parallax > {1.0 / a.dmax} AND ruwe < 1.4 "
                    f"AND radial_velocity IS NOT NULL ORDER BY random_index")
            print('ADQL:', adql)
            t, src = TapPlus(url=a.tap_url).launch_job(adql).get_results().to_pandas(), f'TAP {a.tap_url}'
            if a.save_query:
                t.to_csv(a.save_query, index=False)
        t = t[np.isfinite(t.parallax) & (t.parallax > 0)]
        q = icrs_to_galactocentric(t.ra.values, t.dec.values, t.parallax.values)
    q = q[np.isfinite(q).all(1)]
    q = q[np.linalg.norm(q - C, axis=1) < a.dmax]
    if a.n and len(q) > a.n:
        q = q[np.random.default_rng(a.seed).choice(len(q), a.n, replace=False)]
    print(f'{len(q)} stars within {a.dmax} kpc of the Sun, from {src}')
    return q, src


# ------------------------------------------------------------------------------------------- model
def load_phi(path, which):
    obj = torch.load(path, map_location='cpu')
    sd = obj[which] if isinstance(obj, dict) and which in obj else obj
    if sd is None:                                   # gaia_phi.py stores best=None if no checkpoint was taken
        sd = obj['final']; print(f'{path}: no "{which}" checkpoint, using "final"')
    phi = potential_torch.PhiNN(3, 3, 128); phi.load_state_dict(sd); phi.eval()
    return phi


def derivs(phi, qs, bs=4096):
    """qs: model coords (n,3). Returns Phi, grad Phi, lap Phi in model units."""
    P, G_, Lp = [], [], []
    for i in range(0, len(qs), bs):
        x = torch.tensor(qs[i:i + bs], dtype=torch.float32, requires_grad=True)
        p = phi(x).squeeze(-1)
        g, = torch.autograd.grad(p.sum(), x, create_graph=True)
        lap = sum(torch.autograd.grad(g[:, k].sum(), x, retain_graph=True)[0][:, k] for k in range(3))
        P.append(p.detach().numpy()); G_.append(g.detach().numpy()); Lp.append(lap.detach().numpy())
    return np.concatenate(P), np.concatenate(G_), np.concatenate(Lp)


def rho_pc3(lap):                                    # Poisson, model units -> Msun/pc^3
    return lap * V ** 2 / L ** 2 / (4 * np.pi * GK) / 1e9


# ------------------------------------------------------------------------------------------- tests
def run_tests(phi, q, a, rng):
    out = {}
    qs = q - C
    _, g, lap = derivs(phi, qs)
    rho = rho_pc3(lap)
    rho_b = baryon_model.rho_bar(q[:, 0], q[:, 1], q[:, 2]) / 1e9
    ratio = rho / rho_b
    out['1_poisson_density_at_stars'] = {
        'rho_model_median_Msun_pc3': float(np.median(rho)),
        'rho_model_over_rho_bar_median': float(np.median(ratio)),
        'rho_model_over_rho_bar_p16_p84': [float(np.percentile(ratio, 16)), float(np.percentile(ratio, 84))],
        'frac_rho_negative': float(np.mean(rho < 0)),
        'frac_rho_below_baryons (unphysical)': float(np.mean(ratio < 1)),
        'note': 'physical: rho > 0 and rho/rho_bar >= 1 (local dark matter is ~0.01 Msun/pc^3, so ~1.1 expected)'}

    # Gauss-law spheres centred on random stars, kept inside the sample volume
    radii = np.array(a.sphere_radii)
    ok = np.where(np.linalg.norm(qs, axis=1) < a.dmax - radii.max())[0]
    cen = qs[rng.choice(ok, min(a.n_spheres, len(ok)), replace=False)]
    M = enclosed_mass(phi, torch.tensor(cen, dtype=torch.float32),
                      torch.tensor(np.tile(radii, (len(cen), 1)), dtype=torch.float32), n_dirs=256, G=Gs).detach().numpy()
    Mb = baryon_model.M_bar(cen + C, np.tile(radii, (len(cen), 1)))
    mr = M / Mb
    out['2_gauss_law_spheres'] = {
        'n_spheres': int(len(cen)), 'radii_kpc': radii.tolist(),
        'M_enc_over_M_bar_median': np.median(mr, 0).tolist(),
        'M_enc_over_M_bar_p16': np.percentile(mr, 16, 0).tolist(),
        'M_enc_over_M_bar_p84': np.percentile(mr, 84, 0).tolist(),
        'frac_below_baryons': np.mean(mr < 1, 0).tolist()}

    # circular speed from the radial force near the midplane
    R = np.hypot(q[:, 0], q[:, 1]); acc = -g * V ** 2 / L                 # (km/s)^2 / kpc
    aR = -(acc[:, 0] * q[:, 0] + acc[:, 1] * q[:, 1]) / R                 # inward radial acceleration
    mid = np.abs(q[:, 2]) < 0.2
    vc = np.sqrt(np.clip(R * aR, 0, None))
    out['3_circular_speed'] = {
        'n_stars_|z|<0.2kpc': int(mid.sum()),
        'v_c_median_km_s': float(np.median(vc[mid])) if mid.any() else None,
        'v_c_p16_p84': [float(np.percentile(vc[mid], 16)), float(np.percentile(vc[mid], 84))] if mid.any() else None,
        'frac_outward_force': float(np.mean(aR[mid] < 0)) if mid.any() else None,
        'literature_v_c_R0_km_s': VC_LIT}

    _, _, lap0 = derivs(phi, np.zeros((1, 3)))
    out['4_local_density_sun'] = {'rho_sun_Msun_pc3': float(rho_pc3(lap0)[0]),
                                  'rho_bar_sun_Msun_pc3': float(baryon_model.rho_bar(*C) / 1e9),
                                  'literature_rho_total_Msun_pc3': RHO_LIT}

    if a.flows:
        fs = [np.load(f) for f in sorted(glob.glob(f'{a.flows}/flow_*.npz'))]
        fq, fp = fs[0]['q'], fs[0]['p']
        dq = np.mean([f['dq'] for f in fs], 0); dp = np.mean([f['dp'] for f in fs], 0)
        good = np.isfinite(dq).all(1) & np.isfinite(dp).all(1)
        idx = np.where(good)[0]; idx = idx[rng.permutation(len(idx))[:a.n]]
        sc = np.abs(dq[good]).mean()
        _, gf, _ = derivs(phi, fq[idx])
        res = np.abs(np.sum(dp[idx] * gf - dq[idx] * fp[idx], 1)) / sc     # |{H,f}| with the trained Phi
        res0 = np.abs(np.sum(-dq[idx] * fp[idx], 1)) / sc                   # same with a flat Phi
        out['5_stationarity_training_stars'] = {
            'n_flows': len(fs), 'n_stars': int(len(idx)),
            'median_residual': float(np.median(res)), 'median_residual_flat_phi': float(np.median(res0)),
            'residual_reduction_vs_flat': float(1 - np.median(res) / np.median(res0)),
            'note': 'in-sample: these are the stars the potential was trained on'}

    per_star = dict(x=q[:, 0], y=q[:, 1], z=q[:, 2], R=R, rho_model=rho, rho_bar=rho_b,
                    ax=acc[:, 0], ay=acc[:, 1], az=acc[:, 2], v_c=vc)
    return out, per_star, (cen + C, mr)


def make_figure(results, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    cols = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for (name, (summ, ps, (cen, mr))), c in zip(results.items(), cols):
        z = ps['z']; ratio = ps['rho_model'] / ps['rho_bar']
        bins = np.linspace(z.min(), z.max(), 21); mid = 0.5 * (bins[1:] + bins[:-1]); k = np.digitize(z, bins) - 1
        ax[0].plot(mid, [np.median(ratio[k == i]) if np.any(k == i) else np.nan for i in range(len(mid))],
                   color=c, lw=2, label=name)
        radii = summ['2_gauss_law_spheres']['radii_kpc']
        ax[1].plot(radii, summ['2_gauss_law_spheres']['M_enc_over_M_bar_median'], color=c, lw=2, marker='o', ms=8)
        ax[1].fill_between(radii, summ['2_gauss_law_spheres']['M_enc_over_M_bar_p16'],
                           summ['2_gauss_law_spheres']['M_enc_over_M_bar_p84'], color=c, alpha=0.15, lw=0)
        m = np.abs(z) < 0.2
        ax[2].hist(ps['v_c'][m], bins=60, histtype='step', lw=2, color=c)
    ax[0].axhline(1, color='#999999', ls='--', lw=1)
    ax[0].set_xlabel('Galactocentric z [kpc]'); ax[0].set_ylabel('rho_model / rho_baryons (median)')
    ax[0].set_title('Poisson density at star positions (>= 1 is physical)', fontsize=10)
    ax[1].axhline(1, color='#999999', ls='--', lw=1)
    ax[1].set_xlabel('sphere radius [kpc]'); ax[1].set_ylabel('M_enc / M_bar (median, 16-84%)')
    ax[1].set_title('Gauss-law spheres on random stars', fontsize=10)
    ax[2].axvline(VC_LIT, color='#999999', ls='--', lw=1)
    ax[2].set_xlabel('v_c = sqrt(R a_R) [km/s], |z| < 0.2 kpc'); ax[2].set_ylabel('stars')
    ax[2].set_title(f'Circular speed (dashed: {VC_LIT:g} km/s, Eilers+2019)', fontsize=10)
    ax[0].legend(frameon=False, fontsize=8)
    for x in ax: x.spines[['top', 'right']].set_visible(False); x.grid(alpha=0.25, lw=0.6)
    fig.tight_layout(); fig.savefig(path, dpi=150); print('wrote', path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', action='append', required=True, help='.pt from gaia_phi.py (repeat to test several)')
    ap.add_argument('--which', default='best', choices=['best', 'final'])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--npz'); src.add_argument('--csv'); src.add_argument('--query', action='store_true')
    ap.add_argument('--tap-url', default='https://gaia.ari.uni-heidelberg.de/tap', help='ESA: https://gea.esac.esa.int/tap-server/tap')
    ap.add_argument('--query-top', type=int, default=50000); ap.add_argument('--save-query')
    ap.add_argument('--dmax', type=float, default=1.0, help='keep stars within this distance of the Sun [kpc]')
    ap.add_argument('--n', type=int, default=20000); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-spheres', type=int, default=200)
    ap.add_argument('--sphere-radii', type=float, nargs='+', default=[0.1, 0.2, 0.3])
    ap.add_argument('--flows', help='folder of flow_*.npz from gaia_flows.py (enables test 5)')
    ap.add_argument('--out', default=str(HERE / 'test_results'))
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    q, src = load_subset(a)
    results, summary = {}, {'source': src, 'n_stars': int(len(q)), 'checkpoint': a.which, 'models': {}}
    for m in a.model:
        name = Path(m).stem
        print(f'--- {name}')
        summ, ps, sph = run_tests(load_phi(m, a.which), q, a, np.random.default_rng(a.seed))
        results[name] = (summ, ps, sph); summary['models'][name] = summ
        print(json.dumps(summ, indent=1))
        import pandas as pd
        pd.DataFrame(ps).to_csv(out / f'per_star_{name}.csv', index=False)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    make_figure(results, out / 'gaia_tests.png')
    print('wrote', out / 'summary.json')


if __name__ == '__main__':
    main()
