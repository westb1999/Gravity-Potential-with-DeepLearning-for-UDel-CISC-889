"""Compare the fitted potentials trained on the DR3 flows (phi_results/) with the same configurations on the DR4 flows (phi_dr4/).
Same recipe in both: 3,000 steps, lr 3e-3, seeds 0-2, best checkpoint by the unsupervised stationarity loss.
Each config = (arm, flux weight w, hi_scale, pool radius, n_pool). Metrics are the ones gaia_phi.py writes:
  rho_sun      local total density from Poisson at the Sun [Msun/pc^3]      (literature ~ 0.10)
  Sigma_z1p0   surface density within |z|<1 kpc at R0 [Msun/pc^2]          (literature ~ 70)
  M_ratio      M_enc(r) / M_bar(r) around the Sun, r = 0.1..0.6 kpc          (physical >= 1)
usage: python compare_phi_dr3_dr4.py --a phi_results --b phi_dr4 --out figures
"""
import argparse, collections, glob, json, sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--a", default="phi_results"); ap.add_argument("--b", default="phi_dr4"); ap.add_argument("--out", default="figures")
ap.add_argument("--a-label", default="DR3"); ap.add_argument("--b-label", default="DR4")
args = ap.parse_args()
out = Path(args.out); out.mkdir(exist_ok=True)
A, B = args.a_label, args.b_label
COL = {A: "#4c72b0", B: "#dd8452"}


def key(c):
    arm = c["arm"]; pool = "wide pool" if c.get("pool_rmax", 0.5) != 0.5 else "default pool"
    if arm == "lower": return f"lower w={c['w']:g}", pool
    if arm == "lohi": return f"lohi ≤{c['hi_scale']:g}·M_bar", pool
    return arm, pool


def load(d):
    G = collections.defaultdict(list)
    for f in sorted(glob.glob(str(Path(d) / "*.json"))):
        j = json.load(open(f)); G[key(j["cfg"])].append(j["best"])
    return G


GA, GB = load(args.a), load(args.b)
order = ["baseline", "monopos", "lower w=0.1", "lower w=0.3", "lower w=1", "lohi ≤1.3·M_bar", "lohi ≤1.6·M_bar"]
rows, table = [], {}
for pool in ("default pool", "wide pool"):
    for arm in order:
        if (arm, pool) in GA or (arm, pool) in GB:
            r = {"config": arm, "pool": pool}
            for lab, G in ((A, GA), (B, GB)):
                v = G.get((arm, pool), [])
                if v:
                    for m in ("rho_sun", "Sigma_z1p0"):
                        x = np.array([d[m] for d in v]); r[f"{lab}_{m}"] = (float(x.mean()), float(x.std()), len(x))
                    mr = np.array([d["M_ratio"] for d in v]); r[f"{lab}_M_ratio"] = mr.mean(0).tolist(); r[f"{lab}_r"] = v[0]["r"]
            rows.append(r)
json.dump(rows, open(out / "phi_dr3_vs_dr4.json", "w"), indent=1)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})
main = [r for r in rows if r["pool"] == "default pool"]
x = np.arange(len(main)); w = 0.38

# ---- Figure 1: local density and surface density, per configuration
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for a_, m, lab_y, ref in ((ax[0], "rho_sun", "ρ at the Sun [M☉/pc³]", 0.10), (ax[1], "Sigma_z1p0", "Σ(<1 kpc) at R0 [M☉/pc²]", 70)):
    for i, L in enumerate((A, B)):
        mu = [r.get(f"{L}_{m}", (np.nan, 0, 0))[0] for r in main]; sd = [r.get(f"{L}_{m}", (np.nan, 0, 0))[1] for r in main]
        a_.bar(x + (i - .5) * w, mu, w, yerr=sd, color=COL[L], capsize=2.5, label=L)
    a_.axhline(ref, color="k", ls="--", lw=1, label=f"literature ≈ {ref:g}")
    a_.set_xticks(x); a_.set_xticklabels([r["config"] for r in main], rotation=35, ha="right", fontsize=9); a_.set_ylabel(lab_y)
ax[0].legend(frameon=False); fig.suptitle("Potential fits on the DR3 vs DR4 flows (same recipe; mean ± sd over 3 seeds)", y=1.02)
fig.tight_layout(); fig.savefig(out / "phi_dr3_vs_dr4_1_density.png", bbox_inches="tight"); plt.close(fig)

# ---- Figure 2: enclosed mass vs baryons
fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for a_, cfg in zip(ax, ["baseline", "lower w=0.3", "lohi ≤1.3·M_bar"]):
    for r in main:
        if r["config"] != cfg: continue
        for L, ls in ((A, "-"), (B, "--")):
            if f"{L}_M_ratio" in r: a_.plot(r[f"{L}_r"], r[f"{L}_M_ratio"], ls, marker="o", color=COL[L], label=L)
    a_.axhline(1, color="k", ls=":", lw=.8); a_.set_title(cfg); a_.set_xlabel("sphere radius around the Sun [kpc]")
ax[0].set_ylabel("M_enc / M_bar   (physical ≥ 1)"); ax[0].legend(frameon=False)
fig.tight_layout(); fig.savefig(out / "phi_dr3_vs_dr4_2_enclosed_mass.png", bbox_inches="tight"); plt.close(fig)

print(f"{'config':<20}{'pool':<14}" + "".join(f"{L+' rho':>16}{L+' Sigma1':>16}" for L in (A, B)))
for r in rows:
    s = f"{r['config']:<20}{r['pool']:<14}"
    for L in (A, B):
        for m in ("rho_sun", "Sigma_z1p0"):
            t = r.get(f"{L}_{m}"); s += f"{(f'{t[0]:.3f}±{t[1]:.3f} (n={t[2]})' if t else '-'):>16}"
    print(s)
