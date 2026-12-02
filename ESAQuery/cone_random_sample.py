#!/usr/bin/env python
"""
Random samples of Gaia DR3 stars inside a cone on the sky, as a function for training and as a script.

Use from training code
----------------------
    import sys; sys.path.insert(0, '<repo>/ESAQuery')
    from cone_random_sample import fetch_cone_sample, ConeSampler

    # one pull, using the CONE SETTINGS below as defaults (any argument overrides them)
    s = fetch_cone_sample(n=20000, seed=1)
    s['eta']                     # (n, 6) float32, scaled exactly like gaia/gaia_flows.py: (q - C)/L, p/V
    s['q'], s['p']               # Galactocentric kpc, km/s (gaia_fetch.py frame and keys)

    # several pulls that never repeat a star: each call continues the same random order
    sampler = ConeSampler(frame='galactic', lon=0, lat=90, radius=15, dmax=1.0, seed=1, cache_dir='cone_cache')
    for epoch in range(n_epochs):
        if epoch % 5 == 0:
            new = sampler.next(5000)              # 5000 stars not returned before (None once the cone is used up)
            if new is not None:
                eta_train = np.concatenate([eta_train, new['eta']])

How the randomness works
------------------------
Gaia's `random_index` is a random permutation over the whole catalogue. Stars in the cone are ordered by
MOD(random_index + offset, N), with the offset set by the seed, and the TOP n are taken. That gives a uniform random subset
of the cone, and the same seed always gives the same stars. Different seeds give different samples (they overlap only
by chance, in proportion to n / stars-in-cone). For guaranteed non-overlapping pulls, use ConeSampler or pass
`after=` (the `next_after` value from the previous pull). This continues the same order past the last star returned.

Cuts default to the gaia_fetch.py selection (radial velocity present, RUWE < 1.4, parallax_over_error > 10).
Server: the ARI Heidelberg mirror by default, as in Testign.py. ESA is https://gea.esac.esa.int/tap-server/tap,
where sync jobs stop at 2000 rows. Large pulls use async jobs automatically.

Command line (same defaults; flags override for one run)
---------------------------------------------------------
  python cone_random_sample.py                         # writes gaia_cone_sample.csv / .npz
  python cone_random_sample.py --l 0 --b 90 --radius 15 --dmax 1 --n 50000 --seed 3
  python cone_random_sample.py --print-only
"""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np

# ===================================================================================================
# CONE SETTINGS: edit these. They are the defaults for fetch_cone_sample(), ConeSampler and the CLI.
# ---------------------------------------------------------------------------------------------------
CONE_FRAME = 'icrs'        # 'icrs': centre given as (RA, Dec);  'galactic': centre given as (l, b)
CONE_LON = 56.75           # cone direction, longitude angle [deg]: RA if icrs, l if galactic (default: Pleiades)
CONE_LAT = 24.12           # cone direction, latitude angle  [deg]: Dec if icrs, b if galactic
CONE_RADIUS = 1.0          # cone size: half-opening angle [deg] (the cone covers 2*CONE_RADIUS across)
CONE_DMAX = None           # cone depth: max distance from the Sun [kpc], None = no limit
N_STARS = 1000             # how many random stars to draw per pull
SEED = 0                   # 0 = Gaia random_index order; other values give different reproducible samples
# Examples:  Galactic centre  -> 'galactic', 0, 0     North Galactic Pole -> 'galactic', 0, 90
#            toward rotation  -> 'galactic', 90, 0   anticentre          -> 'galactic', 180, 0
# ===================================================================================================

TAP_URL = 'https://gaia.ari.uni-heidelberg.de/tap'
# Gaia release to query: environment variable GAIA_RELEASE = 'dr3' or 'dr4' (default dr4).
# N = rows in the table; random_index runs over 0..N-1 (checked against the archive: DR3 in 2026-11, DR4 on 2026-12-02).
# Never mix releases in one training set: the same star is in both with different measurements.
RELEASES = {'dr3': ('gaiadr3.gaia_source', 1811709771), 'dr4': ('gaiadr4.gaia_source', 2000033276)}
GAIA_RELEASE = os.environ.get('GAIA_RELEASE', 'dr4').lower()
if GAIA_RELEASE not in RELEASES:
    raise SystemExit(f'GAIA_RELEASE must be one of {list(RELEASES)}, got {GAIA_RELEASE!r}')
GAIA_TABLE, N_GAIA = RELEASES[GAIA_RELEASE]
COLS = 'source_id, ra, dec, l, b, parallax, pmra, pmdec, radial_velocity, phot_g_mean_mag, bp_rp, ruwe'
# training scaling, identical to gaia/gaia_flows.py and gaia/gaia_phi.py
L_SCALE, V_SCALE = 1.0, 100.0
C_SUN = np.array([-8.122, 0.0, 0.0208])
A_ICRS_TO_GAL = np.array([[-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
                          [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
                          [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669]])


def galactic_to_icrs(l_deg, b_deg):
    """Galactic (l, b) -> ICRS (ra, dec) in degrees (transpose of the ICRS->Galactic matrix)."""
    l, b = np.radians(l_deg), np.radians(b_deg)
    x = A_ICRS_TO_GAL.T @ np.array([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)])
    return float(np.degrees(np.arctan2(x[1], x[0])) % 360), float(np.degrees(np.arcsin(x[2])))


def cone_center_icrs(frame=CONE_FRAME, lon=CONE_LON, lat=CONE_LAT):
    if frame.lower() == 'icrs':
        return float(lon), float(lat)
    if frame.lower() == 'galactic':
        return galactic_to_icrs(lon, lat)
    raise ValueError(f"frame must be 'icrs' or 'galactic', got {frame!r}")


def seed_offset(seed):
    return 0 if not seed else int(np.random.default_rng(seed).integers(1, N_GAIA))


def build_query(ra, dec, radius, n, seed=0, dmax=None, require_rv=True, ruwe_max=1.4, poe_min=10.0,
                gmag_max=None, after=None):
    """ADQL for the TOP n stars of the cone in seeded random order, continuing past key `after` if given."""
    key = f"MOD(random_index + {seed_offset(seed)}, {N_GAIA})"
    where = [f"1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius}))",
             f"parallax_over_error > {poe_min}", f"ruwe < {ruwe_max}"]
    if require_rv:
        where.append("radial_velocity IS NOT NULL")
    if dmax:
        where.append(f"parallax > {1.0 / dmax:.6f}")           # d < dmax kpc  (parallax in mas)
    if gmag_max:
        where.append(f"phot_g_mean_mag < {gmag_max}")
    if after is not None:
        where.append(f"{key} > {int(after)}")
    return (f"SELECT TOP {n} {COLS}, {key} AS rkey\nFROM {GAIA_TABLE}\nWHERE "
            + "\n  AND ".join(where) + f"\nORDER BY rkey")


def to_galactocentric(t):
    """Same conversion and solar frame as gaia/gaia_fetch.py (R0 = 8.122 kpc, z_sun = 20.8 pc,
    v_sun = (12.9, 245.6, 7.78) km/s). Returns q [kpc], p [km/s] and the boolean mask of rows kept."""
    keep = (np.isfinite(t.parallax.values) & (t.parallax.values > 0) & np.isfinite(t.radial_velocity.values)
            & np.isfinite(t.pmra.values) & np.isfinite(t.pmdec.values))
    t = t[keep]
    ra, dec = np.radians(t.ra.values), np.radians(t.dec.values); k = 4.740470446
    d = 1.0 / t.parallax.values
    cr, sr, cd, sd = np.cos(ra), np.sin(ra), np.cos(dec), np.sin(dec)
    xyz = np.stack([cd * cr, cd * sr, sd], 1) * d[:, None]
    e_ra = np.stack([-sr, cr, 0 * sr], 1); e_dec = np.stack([-sd * cr, -sd * sr, cd], 1); e_r = np.stack([cd * cr, cd * sr, sd], 1)
    vel = e_ra * (k * d * t.pmra.values)[:, None] + e_dec * (k * d * t.pmdec.values)[:, None] + e_r * t.radial_velocity.values[:, None]
    xg, vg = xyz @ A_ICRS_TO_GAL.T, vel @ A_ICRS_TO_GAL.T
    R0, zsun, vsun = 8.122, 0.0208, np.array([12.9, 245.6, 7.78])
    th = np.arcsin(zsun / R0)
    Rot = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    q = xg @ Rot.T + np.array([-R0 * np.cos(th), 0.0, zsun]); p = vg @ Rot.T + vsun
    return q, p, keep


def _run_tap(adql, tap_url, use_async):
    from astroquery.utils.tap.core import TapPlus
    tap = TapPlus(url=tap_url, verbose=False)
    job = tap.launch_job_async(adql, verbose=False) if use_async else tap.launch_job(adql, verbose=False)
    return job.get_results().to_pandas()


def fetch_cone_sample(n=N_STARS, *, frame=CONE_FRAME, lon=CONE_LON, lat=CONE_LAT, radius=CONE_RADIUS,
                      dmax=CONE_DMAX, seed=SEED, after=None, require_rv=True, ruwe_max=1.4, poe_min=10.0,
                      gmag_max=None, tap_url=TAP_URL, use_async=None, cache_dir=None, exclude_ids=None,
                      verbose=True):
    """
    Pull a random sample of up to n Gaia DR3 stars from a cone. Every argument defaults to the CONE SETTINGS block.

    after       continue the seeded random order past this key (the `next_after` of a previous pull), so pulls
                never overlap. ConeSampler does this for you.
    cache_dir   if given, each pull is saved there as CSV and reused on the next identical call (no re-query).
    exclude_ids source_ids to drop from the result (e.g. stars already in your training set).
    use_async   None = async when n > 2000.

    Returns a dict:
      eta        (m, 6) float32, training-scaled like gaia_flows.py: [(q - C)/L, p/V]   (m <= n; 6D rows only)
      q, p       (m, 3) Galactocentric kpc and km/s;  G (m,) G magnitude;  source_id (m,)
      table      the raw pandas table (all returned rows, including any without 6D data)
      next_after key to pass as `after` for the next non-overlapping pull (None if nothing came back)
      exhausted  True if the cone had fewer than n stars left
      adql       the query that was run
    """
    import pandas as pd
    ra, dec = cone_center_icrs(frame, lon, lat)
    adql = build_query(ra, dec, radius, n, seed, dmax, require_rv, ruwe_max, poe_min, gmag_max, after)
    if use_async is None:
        use_async = n > 2000

    t = None
    if cache_dir:
        h = hashlib.sha1(json.dumps([adql, tap_url]).encode()).hexdigest()[:16]
        cache = Path(cache_dir) / f'cone_{h}.csv'
        if cache.exists():
            t = pd.read_csv(cache)
            if verbose: print(f'[cone] {len(t)} stars from cache {cache}')
    if t is None:
        if verbose: print(f'[cone] querying {tap_url}: centre RA {ra:.3f} Dec {dec:.3f}, r {radius} deg, n {n}, seed {seed}, after {after}')
        t = _run_tap(adql, tap_url, use_async)
        if verbose: print(f'[cone] {len(t)} stars returned')
        if cache_dir:
            cache.parent.mkdir(parents=True, exist_ok=True); t.to_csv(cache, index=False)

    t.columns = [c.lower() for c in t.columns]
    next_after = int(t.rkey.max()) if len(t) else None
    exhausted = len(t) < n
    if exclude_ids is not None and len(t):
        t = t[~t.source_id.isin(np.asarray(list(exclude_ids)))]

    q, p, keep = to_galactocentric(t) if require_rv and len(t) else (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(len(t), bool))
    eta = np.concatenate([(q - C_SUN) / L_SCALE, p / V_SCALE], 1).astype('f4')
    return dict(eta=eta, q=q, p=p, G=t.phot_g_mean_mag.values[keep], source_id=t.source_id.values[keep],
                table=t, next_after=next_after, exhausted=exhausted, adql=adql)


class ConeSampler:
    """Repeated, non-overlapping random pulls from one cone. Keyword arguments are those of fetch_cone_sample."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.after = kwargs.pop('after', None)
        self.exhausted = False
        self.n_pulled = 0

    def next(self, n=N_STARS):
        """Return the next pull (dict as fetch_cone_sample), or None once the cone has no stars left."""
        if self.exhausted:
            return None
        s = fetch_cone_sample(n, after=self.after, **self.kwargs)
        if s['next_after'] is None:
            self.exhausted = True
            return None
        self.after, self.exhausted = s['next_after'], s['exhausted']
        self.n_pulled += len(s['eta'])
        return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    icrs = CONE_FRAME.lower() == 'icrs'
    ap.add_argument('--ra', type=float, default=CONE_LON if icrs else None, help='cone centre RA [deg]')
    ap.add_argument('--dec', type=float, default=CONE_LAT if icrs else None, help='cone centre Dec [deg]')
    ap.add_argument('--l', type=float, default=None if icrs else CONE_LON, help='cone centre Galactic longitude [deg]')
    ap.add_argument('--b', type=float, default=None if icrs else CONE_LAT, help='cone centre Galactic latitude [deg]')
    ap.add_argument('--radius', type=float, default=CONE_RADIUS, help='cone half-opening angle [deg]')
    ap.add_argument('--n', type=int, default=N_STARS); ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--dmax', type=float, default=CONE_DMAX, help='max distance [kpc]')
    ap.add_argument('--gmag-max', type=float); ap.add_argument('--ruwe-max', type=float, default=1.4)
    ap.add_argument('--poe-min', type=float, default=10.0)
    ap.add_argument('--no-rv', action='store_true', help='do not require a radial velocity (5D only, no npz)')
    ap.add_argument('--tap-url', default=TAP_URL)
    ap.add_argument('--out', default='gaia_cone_sample')
    ap.add_argument('--print-only', action='store_true')
    a = ap.parse_args()

    if (a.l is None) != (a.b is None):
        ap.error('--l and --b go together')
    frame, lon, lat = ('galactic', a.l, a.b) if a.l is not None else ('icrs', a.ra, a.dec)
    kw = dict(frame=frame, lon=lon, lat=lat, radius=a.radius, dmax=a.dmax, seed=a.seed, require_rv=not a.no_rv,
              ruwe_max=a.ruwe_max, poe_min=a.poe_min, gmag_max=a.gmag_max)
    if a.print_only:
        ra, dec = cone_center_icrs(frame, lon, lat)
        print(build_query(ra, dec, a.radius, a.n, a.seed, a.dmax, not a.no_rv, a.ruwe_max, a.poe_min, a.gmag_max))
        return
    s = fetch_cone_sample(a.n, tap_url=a.tap_url, **kw)
    if s['exhausted']:
        print('  fewer stars than asked for: the cone has no more stars passing the cuts')
    s['table'].to_csv(f'{a.out}.csv', index=False); print('wrote', f'{a.out}.csv')
    if not a.no_rv and len(s['q']):
        np.savez(f'{a.out}.npz', q=s['q'], p=s['p'], G=s['G'])
        print('wrote', f'{a.out}.npz', f"({len(s['q'])} stars with 6D data, Galactocentric)")


if __name__ == '__main__':
    main()
