"""Compare two sets of Gaia normalizing flows (e.g. DR3 vs DR4, same recipe) and write figures + a JSON of the numbers.

usage: python compare_flows_dr3_dr4.py --a ../weights/gaia_flows --a-data gaia_6d.npz --a-label DR3 \
                                       --b flows_dr4 --b-data gaia_dr4_6d.npz --b-label DR4 --out figures

Metrics (all computed within one flow set, so they do not need the two releases to contain the same stars):
  loss        mean of the last 20 training steps of each flow (negative log-likelihood per star, in scaled coordinates).
              Absolute values are NOT comparable between releases (different stars); the spread between flows is.
  rel scatter sqrt(mean over stars, components of the variance across flows) / sqrt(mean of (ensemble mean)^2),
              for dq and dp separately, after the same 99.9% outlier clip gaia_phi.py applies. 0 = flows agree exactly.
  pair corr   mean Pearson correlation over all flow pairs of the flattened gradient arrays (1 = identical).
  ens. S/N    median over stars of |ensemble mean| / (std across flows / sqrt(n_flows)), per component.
"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True); ap.add_argument("--a-data", required=True); ap.add_argument("--a-label", default="A")
ap.add_argument("--b", required=True); ap.add_argument("--b-data", required=True); ap.add_argument("--b-label", default="B")
ap.add_argument("--no-samples", action="store_true", help="skip figure 1 (use when both sets are trained on the same stars)")
ap.add_argument("--out", default="figures"); ap.add_argument("--tag", default="dr3_vs_dr4_30ep")
args = ap.parse_args()
out = Path(args.out); out.mkdir(exist_ok=True)
COL = {args.a_label: "#4c72b0", args.b_label: "#dd8452"}
SETS = [(args.a_label, args.a, args.a_data), (args.b_label, args.b, args.b_data)]


def load(d):
    fs = [np.load(p) for p in sorted(glob.glob(str(Path(d) / "flow_*.npz")))]
    return fs


def clip(g):
    """Same per-star outlier clip as gaia_phi.py (drop stars whose max |component| of the ensemble mean is in the top 0.1%)."""
    ok = np.isfinite(g).all((0, 2))
    m = np.abs(g.mean(0)).max(1)
    return ok & (m < np.quantile(m[ok], 0.999))


res, flows, data = {}, {}, {}
for lab, d, dat in SETS:
    fs = load(d); flows[lab] = fs
    dz = np.load(dat); data[lab] = dz
    n = len(fs); r = {"n_flows": n, "epochs": int(fs[0]["epochs"]), "n_stars_train": int(len(dz["q"]))}
    loss = np.array([f["loss"] for f in fs])
    r["steps_per_flow"] = int(loss.shape[1])
    fin = loss[:, -20:].mean(1); r["final_loss_mean"] = float(fin.mean()); r["final_loss_std"] = float(fin.std()); r["final_loss_min"] = float(fin.min()); r["final_loss_max"] = float(fin.max())
    dq = np.stack([f["dq"] for f in fs]); dp = np.stack([f["dp"] for f in fs])
    r["finite_frac_dq"] = float(np.isfinite(dq).all((0, 2)).mean())
    ok = clip(dq) & clip(dp); r["n_eval_used"] = int(ok.sum())
    for nm, g in (("dq", dq[:, ok]), ("dp", dp[:, ok])):
        mean = g.mean(0); var = g.var(0, ddof=1)
        r[f"rel_scatter_{nm}"] = float(np.sqrt(var.mean()) / np.sqrt((mean ** 2).mean()))
        flat = g.reshape(n, -1); cc = np.corrcoef(flat); r[f"pair_corr_{nm}"] = float(cc[np.triu_indices(n, 1)].mean())
        r[f"pair_corr_{nm}_min"] = float(cc[np.triu_indices(n, 1)].min())
        sn = np.abs(mean) / (np.sqrt(var) / np.sqrt(n) + 1e-30); r[f"ens_SN_median_{nm}"] = [float(np.median(sn[:, c])) for c in range(3)]
        # same, one star at a time: fraction of stars where all flows agree on the sign of the gradient component
        sgn = np.sign(g); r[f"sign_agree_{nm}"] = [float((np.abs(sgn[:, :, c].sum(0)) == n).mean()) for c in range(3)]
    res[lab] = r
    flows[lab + "_cache"] = dict(loss=loss, dq=dq[:, ok], dp=dp[:, ok])

# data summary
for lab, _, _ in SETS:
    dz = data[lab]; q = dz["q"]; p = dz["p"]
    C = np.array([-8.122, 0.0, 0.0208]); rr = np.linalg.norm(q - C, axis=1)
    res[lab].update(dist_from_sun_kpc_median=float(np.median(np.linalg.norm(q - C, axis=1))), v_mean=[float(x) for x in p.mean(0)],
                    v_std=[float(x) for x in p.std(0)], G_median=float(np.nanmedian(dz["G"])), G_max=float(np.nanmax(dz["G"])))
json.dump(res, open(out / f"{args.tag}.json", "w"), indent=1)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})
A, B = args.a_label, args.b_label

# ---- Figure 1: the two training samples
if not args.no_samples:
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    C = np.array([-8.122, 0.0, 0.0208])
    for lab in (A, B):
        dz = data[lab]; q, p = dz["q"], dz["p"]; c = COL[lab]
        w = np.ones(len(q)) / len(q)
        ax[0].hist(np.linalg.norm(q - C, axis=1), bins=50, range=(0, 1.0), weights=w, histtype="step", color=c, lw=1.6, label=f"{lab} (N={len(q):,})")
        ax[1].hist(dz["G"], bins=50, range=(5, 17.5), weights=w, histtype="step", color=c, lw=1.6)
        ax[2].hist(p[:, 1], bins=60, range=(100, 340), weights=w, histtype="step", color=c, lw=1.6)
        ax[3].hist(q[:, 2] * 1000, bins=60, range=(-1000, 1000), weights=w, histtype="step", color=c, lw=1.6)
    ax[0].set_xlabel("distance from the Sun [kpc]"); ax[1].set_xlabel("G [mag]"); ax[2].set_xlabel("v_y (rotation direction) [km/s]"); ax[3].set_xlabel("z above the plane [pc]")
    ax[0].set_ylabel("fraction of stars"); ax[0].legend(frameon=False)
    fig.suptitle("Training samples: same cuts (RV present, RUWE<1.4, parallax S/N>10, d<1 kpc)", y=1.02)
    fig.tight_layout(); fig.savefig(out / f"{args.tag}_1_samples.png", bbox_inches="tight"); plt.close(fig)

# ---- Figure 2: training loss
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
def smooth(x, k=200):
    return np.convolve(x, np.ones(k) / k, mode="valid")
for lab in (A, B):
    L = flows[lab + "_cache"]["loss"]; ep = res[lab]["epochs"]; xs = np.linspace(0, ep, L.shape[1])
    sm = np.array([smooth(l) for l in L]); xx = xs[len(xs) - sm.shape[1]:]
    ax[0].plot(xx, sm.mean(0), color=COL[lab], lw=1.8, label=lab); ax[0].fill_between(xx, sm.min(0), sm.max(0), color=COL[lab], alpha=.25)
    ax[1].plot(xx, sm.mean(0), color=COL[lab], lw=1.8); ax[1].fill_between(xx, sm.min(0), sm.max(0), color=COL[lab], alpha=.25)
    fin = L[:, -20:].mean(1)
    ax[2].scatter(np.full(len(fin), 0 if lab == A else 1) + np.random.default_rng(0).uniform(-.12, .12, len(fin)), fin, color=COL[lab], s=22)
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("training loss (NLL per star, 200-step mean)"); ax[0].legend(frameon=False); ax[0].set_title("all epochs")
ax[1].set_xlabel("epoch"); ax[1].set_xlim(5, 30); ax[1].set_ylim(7.5, 8.6); ax[1].set_title("zoom (band = min/max of 16 flows)")
ax[2].set_xticks([0, 1]); ax[2].set_xticklabels([A, B]); ax[2].set_ylabel("final loss (last 20 steps), one dot per flow"); ax[2].set_title("final loss per flow")
fig.tight_layout(); fig.savefig(out / f"{args.tag}_2_loss.png", bbox_inches="tight"); plt.close(fig)

# ---- Figure 3: how well do the 16 flows agree?
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
names = ["rel. scatter dq", "rel. scatter dp"]
x = np.arange(2); w = 0.36
for i, lab in enumerate((A, B)):
    v = [res[lab]["rel_scatter_dq"], res[lab]["rel_scatter_dp"]]
    b = ax[0].bar(x + (i - .5) * w, v, w, color=COL[lab], label=lab)
    for xi, vi in zip(x + (i - .5) * w, v): ax[0].text(xi, vi + .01, f"{vi:.2f}", ha="center", fontsize=9)
ax[0].set_xticks(x); ax[0].set_xticklabels(["∂f/∂q", "∂f/∂p"]); ax[0].set_ylabel("scatter between flows / mean gradient"); ax[0].set_ylim(0, 0.62); ax[0].legend(frameon=False, loc="upper center", ncol=2); ax[0].set_title("flow-to-flow scatter (lower = better)")
for i, lab in enumerate((A, B)):
    v = [res[lab]["pair_corr_dq"], res[lab]["pair_corr_dp"]]
    ax[1].bar(x + (i - .5) * w, v, w, color=COL[lab])
    for xi, vi in zip(x + (i - .5) * w, v): ax[1].text(xi, vi + .01, f"{vi:.2f}", ha="center", fontsize=9)
ax[1].set_xticks(x); ax[1].set_xticklabels(["∂f/∂q", "∂f/∂p"]); ax[1].set_ylabel("mean pairwise correlation between flows"); ax[1].set_ylim(0, 1); ax[1].set_title("flow-to-flow correlation (higher = better)")
for lab in (A, B):
    g = flows[lab + "_cache"]["dq"][:, :, 0]; m = np.abs(g).max() ; s = np.quantile(np.abs(g), .995)
    ax[2].scatter(g[0, ::10], g[1, ::10], s=1.5, alpha=.35, color=COL[lab], label=lab, rasterized=True)
lim = max(np.quantile(np.abs(flows[l + "_cache"]["dq"][:2, :, 0]), .995) for l in (A, B))
ax[2].set_xlim(-lim, lim); ax[2].set_ylim(-lim, lim); ax[2].plot([-lim, lim], [-lim, lim], color="k", lw=.7, ls=":")
ax[2].set_xlabel("∂f/∂x, flow 0"); ax[2].set_ylabel("∂f/∂x, flow 1"); ax[2].set_title("two flows, same star (every 10th of 100k)"); ax[2].legend(frameon=False, markerscale=6)
fig.tight_layout(); fig.savefig(out / f"{args.tag}_3_flow_agreement.png", bbox_inches="tight"); plt.close(fig)

# ---- Figure 4: ensemble signal-to-noise
fig, ax = plt.subplots(figsize=(5.6, 3.8))
comp = ["x", "y", "z"]; x = np.arange(3)
for i, lab in enumerate((A, B)):
    ax.bar(x + (i - .5) * w, res[lab]["ens_SN_median_dq"], w, color=COL[lab], label=lab)
ax.set_xticks(x); ax.set_xticklabels([f"∂f/∂{c}" for c in comp]); ax.set_ylabel("median |ensemble mean| / standard error"); ax.legend(frameon=False)
ax.set_title("signal-to-noise of the 16-flow average")
fig.tight_layout(); fig.savefig(out / f"{args.tag}_4_ensemble_SN.png", bbox_inches="tight"); plt.close(fig)

print(json.dumps({k: {kk: vv for kk, vv in v.items()} for k, v in res.items()}, indent=1))
