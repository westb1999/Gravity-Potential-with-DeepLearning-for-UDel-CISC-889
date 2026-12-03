# Training on Gaia DR4

Checked against the archive on 2026-12-02: `gaiadr4.gaia_source` exists on ESA and the Heidelberg mirror, has **2,000,033,276 rows**, and `random_index` runs over 0 to 2,000,033,275. Every column our pipeline reads has the same name and unit as in DR3 (`source_id, random_index, ra, dec, l, b, parallax, parallax_error, parallax_over_error, pmra, pmdec, radial_velocity, radial_velocity_error, phot_g_mean_mag, bp_rp, ruwe`). DR4 has 123 columns against DR3's 152. `astrometric_params_solved` is gone. New quality columns exist (`unreliable_astrometry`, `unreliable_g_photometry`, `tentative_parallax_bias`, `radial_velocity_origin`, `rv_invalid_reason`, `rv_single_outlier_probability`); we do **not** cut on them yet because their meaning is unchecked.

**Do not mix DR3 and DR4 stars in one training set.** The same star is in both with different measurements, and the duplicate check in `gaia_flows.py --extra-cone` (1e-5 kpc) would not catch it. A DR4 run is a full rebuild from DR4, with its own file and output folders. No download from compute nodes is needed.

## 1. Download the base sample (browser, Gaia archive > Advanced ADQL)

Count first, so a `TOP` cap never truncates the sky (a cap without `random_index` returns sky-ordered stars):

```sql
SELECT COUNT(*) FROM gaiadr4.gaia_source
WHERE radial_velocity IS NOT NULL AND ruwe < 1.4 AND parallax_over_error > 10 AND parallax > 1
  AND random_index < 100000000
```

If the count is below about 900,000, download it. If it is larger, scale the cutoff down (new cutoff = 100000000 x 800000 / count):

```sql
SELECT source_id, ra, dec, parallax, pmra, pmdec, radial_velocity, phot_g_mean_mag
FROM gaiadr4.gaia_source
WHERE radial_velocity IS NOT NULL AND ruwe < 1.4 AND parallax_over_error > 10 AND parallax > 1
  AND random_index < 100000000
```

Same cuts as the DR3 sample (RV present, RUWE < 1.4, parallax/error > 10, within 1 kpc). Download as CSV.

## 2. Convert and check (local)

```bash
cd gaia
python gaia_fetch.py --csv path/to/dr4_result.csv --out gaia_dr4_6d.npz
```

Then check, as for DR3: the declination and RA histograms are roughly uniform (full sky, not one hemisphere), the mean `q` is near (-8.1, 0, 0.01) kpc, and the mean `p` is near (2, 222, 0) km/s. A number of stars far from about 550k is fine, but it changes run time.

## 3. Upload and train the flows on Expanse

Upload `gaia_dr4_6d.npz` to `.../CISC889/gaia/` with Globus (as before), and make sure the current `gaia_flows.py` and `sbatch/run_gaia_flows.sbatch` are uploaded. Then (the user submits; array 0-15):

```bash
sbatch --export=ALL,DATA=gaia_dr4_6d.npz,OUTDIR=flows_dr4 .../CISC889/sbatch/run_gaia_flows.sbatch
```

`flows_dr4/` keeps DR3's `flows/` untouched. The env needs only numpy, scipy, matplotlib and torch (no astroquery).

## 4. Train the potentials (local, CPU, as for DR3)

Pull `flows_dr4/` back with Globus, then (the arms used for DR3):

```bash
cd gaia
for s in 0 1 2; do
  python gaia_phi.py --flows flows_dr4 --outdir phi_dr4 --arm baseline --seed $s
  python gaia_phi.py --flows flows_dr4 --outdir phi_dr4 --arm lower --w 0.3 --pool-rmax 0.6 --n-pool 600 --seed $s
  python gaia_phi.py --flows flows_dr4 --outdir phi_dr4 --arm lohi --hi-scale 1.3 --pool-rmax 0.6 --n-pool 600 --seed $s
  python gaia_phi.py --flows flows_dr4 --outdir phi_dr4 --arm lohi --hi-scale 1.6 --pool-rmax 0.6 --n-pool 600 --seed $s
done
```

Then rerun the cylinder and cone diagnostics (`cyl_diag.py`, `cone_diag.py`) on the DR4 potentials and compare with DR3.

## 5. Cone pulls (optional, PR #10)

`ESAQuery/cone_random_sample.py` reads the release from the environment: `GAIA_RELEASE=dr4` (the default) or `dr3`. Its cache key includes the query text, so the two releases never share cache files. This is for extra cone stars only; it does not replace step 1.

## Not verified

- The ADQL above has not been run against the DR4 archive (the servers were overloaded on release day).
- The row count and `random_index` range were checked; the number of DR4 stars passing the cuts was not.
- The new DR4 quality flags are not used; whether DR4 needs a parallax zero-point correction was not checked.

## Epoch sweep (flow training length)

`gauss_flux/sbatch/submit_dr4_sweep.sh` was written to submit the 60, 90 and 120-epoch 16-flow batches (only 60 was kept: 90 and 120 were cancelled after 60 showed no change, see `DR4_RESULTS.md`), on `gaia_dr4_6d.npz` (the 30-epoch batch was submitted by hand into `flows_dr4`),
writing `flows_dr4_e60`, `flows_dr4_e90`, `flows_dr4_e120`. Flow ids 0-15 (hence seeds) are the same in every batch,
so the epoch count is the only difference. Compare the flow-to-flow scatter of df/dq, df/dp (DR3 at 30 epochs: about 60% of the mean gradient)
and the final loss. Time limits are scaled from the DR3 Expanse logs (3676-5566 s for 30 epochs on 549,189 stars, i.e. 3.0-4.5 min/epoch at 791,581 stars).
