from astroquery.utils.tap.core import TapPlus

# ESA's archive is down for DR4 preparations (seen 2026-11-30), so this uses the
# ARI Heidelberg partner mirror, which serves the same gaiadr3.gaia_source table.
# To go back to ESA, replace the import above and the line below with:
#   from astroquery.gaia import Gaia
#   Gaia.ROW_LIMIT = -1  # default is 50 rows, which surprises a lot of people
# and change launch_job to launch_job_async.
Gaia = TapPlus(url="https://gaia.ari.uni-heidelberg.de/tap")

# Anonymous access works for most things
query = """
SELECT TOP 1000 source_id, ra, dec, parallax, pmra, pmdec,
       phot_g_mean_mag, bp_rp, ruwe
FROM gaiadr3.gaia_source
WHERE parallax_over_error > 10
  AND 1 = CONTAINS(POINT('ICRS', ra, dec),
                   CIRCLE('ICRS', 56.75, 24.12, 1.0))  -- 1 deg cone on the Pleiades
"""
job = Gaia.launch_job(query)   # sync: async jobs hung on this mirror
df = job.get_results().to_pandas()
print(df)
