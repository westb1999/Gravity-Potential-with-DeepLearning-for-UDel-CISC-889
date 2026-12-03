"""Old vs new loss, 30/60/90/120 epochs, on the DR4 flows (30-epoch flows: phi_sweep/, 60-epoch flows: phi_sweep_e60/).
  old  = original Deep Potential loss only (gaia_phi.py --arm baseline)
  new  = Gauss-law flux (lohi, M_enc <= hi*M_bar) + exterior vacuum penalty (--ext 1) + mean gauge pin (--pin 1)
epochs = steps/100 (100 steps of batch 1024 per epoch; Phi sees ~100k stars). 3 seeds per cell. 'best' = checkpoint with the lowest
50-step mean stationarity loss; 'final' = last step.
usage: python compare_phi_sweep.py --a phi_sweep --b phi_sweep_e60 --out figures
"""
import argparse, collections, glob, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding="utf-8")

ap = argparse.ArgumentParser()
ap.add_argument("--a", default="phi_sweep"); ap.add_argument("--b", default="phi_sweep_e60"); ap.add_argument("--out", default="figures")
ap.add_argument("--a-label", default="30-epoch flows"); ap.add_argument("--b-label", default="60-epoch flows")
args = ap.parse_args(); out = Path(args.out); out.mkdir(exist_ok=True)
MODELS = ["old", "new ≤1.3·M_bar", "new ≤1.6·M_bar"]
COL = {"old": "#444444", "new ≤1.3·M_bar": "#0072b2", "new ≤1.6·M_bar": "#d55e00"}
EP = [30, 60, 90, 120]


def mkey(c):
    return "old" if c["arm"] == "baseline" else f"new ≤{c['hi_scale']:g}·M_bar"


def load(d):
    G = collections.defaultdict(list)
    for f in sorted(glob.glob(str(Path(d) / "*.json"))):
        j = json.load(open(f)); G[(mkey(j["cfg"]), j["cfg"]["steps"] // 100)].append(j)
    return G


SW = {args.a_label: load(args.a), args.b_label: load(args.b)}
rows = []
for lab, G in SW.items():
    for m in MODELS:
        for ep in EP:
            v = G.get((m, ep), [])
            if not v: continue
            for which in ("best", "final"):
                b = [d[which] for d in v]
                r = dict(flows=lab, model=m, epochs=ep, checkpoint=which, n=len(v), best_stat=float(np.mean([d["best_stat"] for d in v])))
                for k in ("rho_sun", "Sigma_z1p0", "phi_shell_mean"):
                    x = np.array([y[k] for y in b]); r[k] = [float(x.mean()), float(x.std())]
                mr = np.array([y["M_ratio"] for y in b]); r["M_ratio_mean"] = mr.mean(0).tolist(); r["M_ratio_sd"] = mr.std(0).tolist(); r["r"] = b[0]["r"]
                rows.append(r)
json.dump(rows, open(out / "phi_sweep_old_vs_new.json", "w"), indent=1)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})
LS = {args.a_label: "-", args.b_label: "--"}


def panel(ax, key, ylabel, ref=None, which="best", idx=None, sd=True):
    for lab in SW:
        for m in MODELS:
            rr = [r for r in rows if r["flows"] == lab and r["model"] == m and r["checkpoint"] == which]
            rr.sort(key=lambda r: r["epochs"])
            if not rr: continue
            if idx is None: mu = np.array([r[key][0] for r in rr]); s = np.array([r[key][1] for r in rr])
            else: mu = np.array([r[key + "_mean"][idx] for r in rr]); s = np.array([r[key + "_sd"][idx] for r in rr])
            x = np.array([r["epochs"] for r in rr]) + (3 if lab == args.b_label else 0)
            ax.errorbar(x, mu, yerr=s if sd else None, color=COL[m], ls=LS[lab], marker="o", ms=4, capsize=2, lw=1.4,
                        label=f"{m}, {lab}" if key == "rho_sun" and which == "best" else None)
    if ref is not None: ax.axhline(ref, color="k", ls=":", lw=1)
    ax.set_xlabel("training length [epochs]"); ax.set_ylabel(ylabel); ax.set_xticks(EP)


for which in ("best", "final"):
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.9))
    panel(ax[0], "rho_sun", "ρ at the Sun [M☉/pc³]  (literature ≈ 0.10)", 0.10, which)
    panel(ax[1], "Sigma_z1p0", "Σ(<1 kpc) at R0 [M☉/pc²]  (literature ≈ 70)", 70, which)
    panel(ax[2], "M_ratio", "M_enc / M_bar at r = 0.1 kpc  (physical ≥ 1)", 1.0, which, idx=0)
    panel(ax[3], "M_ratio", "M_enc / M_bar at r = 0.6 kpc  (physical ≥ 1)", 1.0, which, idx=4)
    if which == "best": ax[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"Old vs new loss, {which} checkpoint (mean ± sd over 3 seeds; solid = 30-epoch flows, dashed = 60-epoch flows)", y=1.03)
    fig.tight_layout(); fig.savefig(out / f"phi_sweep_old_vs_new_{'1_physical' if which == 'best' else '2_physical_final'}.png", bbox_inches="tight"); plt.close(fig)

# stationarity loss reached + spread across seeds at 120 epochs
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
for lab in SW:
    for m in MODELS:
        rr = sorted([r for r in rows if r["flows"] == lab and r["model"] == m and r["checkpoint"] == "best"], key=lambda r: r["epochs"])
        ax[0].plot([r["epochs"] + (3 if lab == args.b_label else 0) for r in rr], [r["best_stat"] for r in rr], LS[lab], marker="o", ms=4, color=COL[m])
ax[0].set_xlabel("training length [epochs]"); ax[0].set_ylabel("best stationarity loss (50-step mean, mean of 3 seeds)"); ax[0].set_xticks(EP)
for a_, key, lab_y in ((ax[1], "rho_sun", "ρ at the Sun [M☉/pc³]"), (ax[2], "Sigma_z1p0", "Σ(<1 kpc) [M☉/pc²]")):
    G = SW[args.a_label]
    for i, m in enumerate(MODELS):
        for j, ep in enumerate((30, 120)):
            v = [d["best"][key] for d in G[(m, ep)]]
            a_.scatter(np.full(len(v), i + (j - .5) * .3) + np.random.default_rng(1).uniform(-.04, .04, len(v)), v, color=COL[m], s=28, marker="o" if ep == 30 else "s", facecolor=COL[m] if ep == 30 else "none")
    a_.set_xticks(range(3)); a_.set_xticklabels(["old", "new ≤1.3", "new ≤1.6"]); a_.set_ylabel(lab_y); a_.set_title("each dot = 1 seed (filled: 30 ep, open: 120 ep)", fontsize=9)
ax[1].axhline(0.10, color="k", ls=":", lw=1); ax[2].axhline(70, color="k", ls=":", lw=1)
fig.tight_layout(); fig.savefig(out / "phi_sweep_old_vs_new_3_loss_and_seeds.png", bbox_inches="tight"); plt.close(fig)

print(f"{'flows':<16}{'model':<17}{'ep':>4}{'rho (best)':>16}{'Sigma1 (best)':>16}{'rho (final)':>16}{'Sigma1 (final)':>16}")
for lab in SW:
    for m in MODELS:
        for ep in EP:
            b = [r for r in rows if r["flows"] == lab and r["model"] == m and r["epochs"] == ep and r["checkpoint"] == "best"]
            f = [r for r in rows if r["flows"] == lab and r["model"] == m and r["epochs"] == ep and r["checkpoint"] == "final"]
            if b: print(f"{lab:<16}{m:<17}{ep:>4}{b[0]['rho_sun'][0]:>10.3f}±{b[0]['rho_sun'][1]:.3f}{b[0]['Sigma_z1p0'][0]:>10.1f}±{b[0]['Sigma_z1p0'][1]:<5.1f}{f[0]['rho_sun'][0]:>10.3f}±{f[0]['rho_sun'][1]:.3f}{f[0]['Sigma_z1p0'][0]:>10.1f}±{f[0]['Sigma_z1p0'][1]:<5.1f}")
