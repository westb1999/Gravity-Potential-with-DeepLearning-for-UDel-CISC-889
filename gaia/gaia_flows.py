#!/usr/bin/env python
"""Train one normalizing flow on the scaled Gaia 6D sample, then (same task) evaluate f and df/d(q,p) on a fixed
set of training stars and save them. One flow per task (array); gaia_phi.py averages the ensemble.
Scaling: q' = (q - c)/L, p' = p/V with L = 1 kpc, V = 100 km/s (p is NOT recentred: the Boltzmann equation needs
the inertial-frame velocity); the flow additionally standardises its input internally (a constant rescaling of f,
harmless because the stationarity equation is linear in f).

[CONE PULL] Optional extra training stars from a cone on the sky (added Dec 2026).
With --extra-cone N > 0, up to N extra Gaia DR3 stars are pulled from one cone via ESAQuery/cone_random_sample.py
(ConeSampler) and appended AFTER the stars from --data. With --extra-cone 0 (the default) the script behaves exactly
as before. Cone settings (all optional; anything left out uses the CONE SETTINGS block in cone_random_sample.py):
  --cone-frame icrs|galactic   which sky coordinates --cone-lon/--cone-lat are in
  --cone-lon, --cone-lat       cone direction [deg]  (RA/Dec if icrs, l/b if galactic)
  --cone-radius                cone size: half-opening angle [deg]
  --cone-dmax                  cone depth: max distance from the Sun [kpc]
  --cone-per-pull              how many stars to request per server query (pulls repeat until N is reached)
  --cone-seed                  which reproducible random subset of the cone to take
  --cone-cache                 folder where pulls are saved and reused ('' turns caching off)
Recommended workflow for a flow array (so only one job talks to the Gaia server):
  python gaia_flows.py --extra-cone 20000 --cone-frame galactic --cone-lon 0 --cone-lat 90 --cone-radius 15 \\
                       --cone-dmax 1 --cone-fetch-only          # 1) fill cone_cache/ once
  python gaia_flows.py --flow-id $ID --extra-cone 20000 ...same cone flags...   # 2) every task reads the cache
  python gaia_flows.py --extra-cone 20000 ...same cone flags... --cone-print-query   # (optional) just show the ADQL
"""
import argparse, json, sys, time, numpy as np, torch  # [CONE PULL] json added (records the cone settings in the output)
from pathlib import Path
REPO = next(p for p in [Path(__file__).resolve().parents[2] / "deep-potential-master" / "deep-potential-master", Path(__file__).resolve().parents[1] / "deep-potential-master" / "deep-potential-master",
                        Path(__file__).resolve().parents[1] / "deep-potential-master", Path(__file__).resolve().parents[1] / "PINN"] if (p / "scripts").exists())
sys.path.insert(0, str(REPO / "scripts"))
import flow_torch, potential_torch
L, V = 1.0, 100.0
C = np.array([-8.122, 0.0, 0.0208])
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="gaia_6d.npz"); ap.add_argument("--flow-id", type=int, default=0)
ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--units", type=int, default=16)
ap.add_argument("--batch", type=int, default=1024); ap.add_argument("--n-eval", type=int, default=100000)
ap.add_argument("--max-n", type=int, default=0); ap.add_argument("--outdir", default="flows")

# ---------------------------------------------------------------------------------------------------------------
# [CONE PULL] New command-line options for pulling extra stars from a cone (ESAQuery/cone_random_sample.py).
# Every cone option defaults to None, which means "use the value in the CONE SETTINGS block of
# cone_random_sample.py", so the cone can be set either there (one place for everyone) or per run here.
# ---------------------------------------------------------------------------------------------------------------
cg = ap.add_argument_group("extra cone stars", "optional extra Gaia stars from a cone; see the docstring at the top")
cg.add_argument("--extra-cone", type=int, default=0,
                help="total number of extra cone stars to add to the training set; 0 = off (original behaviour)")
cg.add_argument("--cone-per-pull", type=int, default=5000,
                help="stars requested per server query; the script keeps pulling (never repeating a star) "
                     "until --extra-cone is reached or the cone runs out")
cg.add_argument("--cone-frame", choices=["icrs", "galactic"], default=None,
                help="coordinate frame of --cone-lon/--cone-lat (default: CONE_FRAME in cone_random_sample.py)")
cg.add_argument("--cone-lon", type=float, default=None, help="cone direction: RA (icrs) or l (galactic) [deg]")
cg.add_argument("--cone-lat", type=float, default=None, help="cone direction: Dec (icrs) or b (galactic) [deg]")
cg.add_argument("--cone-radius", type=float, default=None, help="cone size: half-opening angle [deg]")
cg.add_argument("--cone-dmax", type=float, default=None, help="cone depth: max distance from the Sun [kpc]")
cg.add_argument("--cone-seed", type=int, default=None,
                help="random-subset seed for the cone; keep it the SAME for every flow in an ensemble")
cg.add_argument("--cone-cache", default="cone_cache",
                help="folder where each pull is saved and reused on identical reruns ('' = no cache)")
cg.add_argument("--cone-tap-url", default=None, help="TAP server (default: TAP_URL in cone_random_sample.py)")
cg.add_argument("--cone-dedupe-tol", type=float, default=1e-5,
                help="cone stars whose scaled position (q') is within this distance [kpc] of a star already in "
                     "--data are treated as duplicates and dropped")
cg.add_argument("--cone-fetch-only", action="store_true",
                help="do the cone pulls (filling --cone-cache), print a summary and exit without training")
cg.add_argument("--cone-print-query", action="store_true",
                help="print the ADQL of the first cone pull and exit (no server contact, no training)")
# [CONE PULL] end of new options
a = ap.parse_args()

# [CONE PULL] Gather the cone settings once. Only options the user actually gave are passed on, so anything left
# out falls back to the CONE SETTINGS block in cone_random_sample.py.
cone_kw = {k: v for k, v in dict(frame=a.cone_frame, lon=a.cone_lon, lat=a.cone_lat, radius=a.cone_radius,
                                  dmax=a.cone_dmax, seed=a.cone_seed, tap_url=a.cone_tap_url).items() if v is not None}
if a.cone_cache:
    cone_kw["cache_dir"] = a.cone_cache
if (a.cone_lon is None) != (a.cone_lat is None):
    ap.error("--cone-lon and --cone-lat go together (give both or neither)")  # [CONE PULL] half a direction is a mistake
cone_only = a.cone_fetch_only or a.cone_print_query  # [CONE PULL] modes that stop before training

# [CONE PULL] --cone-print-query: show the first cone query with the settings that would be used, then stop.
# Runs before --data is loaded, so it works anywhere (no data file, no server contact).
if a.cone_print_query:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ESAQuery"))  # <repo>/ESAQuery
    import cone_random_sample as crs
    ra, dec = crs.cone_center_icrs(cone_kw.get("frame", crs.CONE_FRAME), cone_kw.get("lon", crs.CONE_LON),
                                   cone_kw.get("lat", crs.CONE_LAT))
    print(crs.build_query(ra, dec, cone_kw.get("radius", crs.CONE_RADIUS),
                          min(a.cone_per_pull, max(a.extra_cone, 1)), cone_kw.get("seed", crs.SEED),
                          cone_kw.get("dmax", crs.CONE_DMAX)))
    raise SystemExit(0)


Path(a.outdir).mkdir(exist_ok=True); out = Path(a.outdir) / f"flow_{a.flow_id:02d}.npz"
if out.exists() and not cone_only: raise SystemExit(f"{out} exists; not overwriting")  # [CONE PULL] skipped in the cone-only modes, which write no flow
d = np.load(a.data); perm = np.random.default_rng(0).permutation(len(d["q"]))  # fixed order, same for every flow
q = (d["q"][perm] - C) / L; p = d["p"][perm] / V
eta = np.concatenate([q, p], 1).astype("f4")
if a.max_n: eta = eta[:a.max_n]
n_base = len(eta)  # [CONE PULL] number of stars from --data, kept so the output records where the split is

# ---------------------------------------------------------------------------------------------------------------
# [CONE PULL] Pull extra stars from the cone and append them to eta.
#  * ConeSampler continues the same seeded random order on each pull, so pulls never repeat a star.
#  * cone_random_sample returns eta already scaled exactly like the lines above: [(q - C)/L, p/V].
#  * The cone stars go AFTER the --data stars. The evaluation set below is eta[:n_eval], so as long as
#    n_eval <= n_base the stars where f and its gradients are saved are unchanged by this option.
#  * Must run before the `mu, sd = ...` line so the flow's standardisation includes the new stars.
# ---------------------------------------------------------------------------------------------------------------
n_cone, cone_info = 0, {}
if a.extra_cone > 0:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ESAQuery"))  # <repo>/ESAQuery
    from cone_random_sample import ConeSampler

    sampler = ConeSampler(**cone_kw)
    pulls = []
    while sum(len(x) for x in pulls) < a.extra_cone:
        need = a.extra_cone - sum(len(x) for x in pulls)
        s = sampler.next(min(a.cone_per_pull, need))  # one server query (or a cache read)
        if s is None:  # cone has no stars left
            break
        pulls.append(s["eta"])
        if sampler.exhausted:  # this pull came back short: the cone is used up
            print(f"[cone] cone exhausted after {sampler.n_pulled} stars (asked for {a.extra_cone})", flush=True)
            break
    extra = np.concatenate(pulls).astype("f4") if pulls else np.zeros((0, 6), "f4")
    n_pulled = len(extra)

    # Drop cone stars that are already in --data. gaia_6d.npz has no source_id, so duplicates are found by
    # position: a cone star within --cone-dedupe-tol [kpc] of a --data star (first 3 columns of eta) is removed.
    if len(extra):
        from scipy.spatial import cKDTree
        dist, _ = cKDTree(eta[:, :3].astype("f8")).query(extra[:, :3].astype("f8"), k=1)
        extra = extra[dist > a.cone_dedupe_tol]
    n_cone = len(extra)
    print(f"[cone] pulled {n_pulled} stars, {n_pulled - n_cone} already in --data, adding {n_cone} "
          f"-> {n_base + n_cone} training stars", flush=True)

    eta = np.concatenate([eta, extra])  # originals first, cone stars after
    cone_info = dict(cone_kw, extra_cone=a.extra_cone, per_pull=a.cone_per_pull, n_pulled=n_pulled, n_added=n_cone)
    if a.cone_fetch_only:
        raise SystemExit(0)  # cache is filled; the flow tasks can now read it without querying the server
elif a.cone_fetch_only:
    ap.error("--cone-fetch-only needs --extra-cone > 0")
if n_cone and a.n_eval > n_base:  # [CONE PULL] warn: the evaluation set would then include cone stars
    print(f"[cone] note: --n-eval {a.n_eval} > {n_base} --data stars, so the evaluation set includes cone stars", flush=True)
# [CONE PULL] end of cone block

mu, sd = eta.mean(0), eta.std(0)
torch.manual_seed(a.flow_id); np.random.seed(a.flow_id)
torch.set_num_threads(1)
flow = flow_torch.NormalizingFlow(6, a.units)
z = torch.tensor((eta - mu) / sd)
t0 = time.time()
hist = flow_torch.train_flow(flow, z, n_epochs=a.epochs, batch_size=a.batch, callback=lambda *x: None)
print(f"trained {a.epochs} epochs on {len(z)} stars in {time.time()-t0:.0f}s; loss {np.mean(hist[:20]):.3f} -> {np.mean(hist[-20:]):.3f}", flush=True)
# f and gradients at the first n_eval stars (the sample is in random order), in scaled (q', p') coordinates
sel = torch.tensor(eta[:a.n_eval]); qg = sel[:, :3].clone().requires_grad_(True); pg = sel[:, 3:].clone().requires_grad_(True)
mu_t, sd_t = torch.tensor(mu), torch.tensor(sd)
def f_star(q_, p_):
    zz = (torch.cat([q_, p_], 1) - mu_t) / sd_t
    _, lp, ld = flow(zz)
    return torch.exp(lp + ld)
f, dq, dp = [], [], []
for i in range(0, len(sel), 4096):
    qq = qg[i:i+4096].detach().clone().requires_grad_(True); pp = pg[i:i+4096].detach().clone().requires_grad_(True)
    r = potential_torch.calc_df_deta(f_star, qq, pp); f.append(r[0].detach()); dq.append(r[1].detach()); dp.append(r[2].detach())
f, dq, dp = torch.cat(f), torch.cat(dq), torch.cat(dp)
print("finite frac", float(torch.isfinite(dq).all(1).float().mean()), "| f range", float(f.min()), float(f.max()), flush=True)
# [CONE PULL] three new keys: n_base / n_cone (how many training stars came from --data / the cone) and cone
# (the cone settings as JSON, '{}' when no cone was used). Existing keys are unchanged, so gaia_phi.py still works.
np.savez(out, q=sel[:, :3].numpy(), p=sel[:, 3:].numpy(), f=f.numpy(), dq=dq.numpy(), dp=dp.numpy(), loss=np.array(hist), epochs=a.epochs,
         n_base=n_base, n_cone=n_cone, cone=json.dumps(cone_info))
