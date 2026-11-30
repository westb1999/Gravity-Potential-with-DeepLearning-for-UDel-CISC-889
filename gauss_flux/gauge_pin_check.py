"""Checks on the (phi + p^2)^2 'gauge' term added to PINN/scripts/potential_torch.py.
Read-only use of the group repo: pass its PINN/scripts path as argv[1]."""
import sys, json, numpy as np, torch
sys.path.insert(0, sys.argv[1]); import potential_torch as P, toy_systems, types, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
torch.manual_seed(0); np.random.seed(0)
_src = open(os.path.join(sys.argv[1], "potential_torch.py"), encoding="utf-8").read()
_line = "gauge_inv = torch.clamp((phi(q) + p**2).abs(),0., np.inf)**2"; assert _line in _src
P0 = types.ModuleType("P0"); exec(_src.replace(_line, "gauge_inv = torch.zeros(1)"), P0.__dict__)   # repo loss minus her term
ps = toy_systems.PlummerSphere()
q, p = ps.sample_df(16384)
q = torch.tensor(q, dtype=torch.float32, requires_grad=True); p = torch.tensor(p, dtype=torch.float32, requires_grad=True)
A = 24*np.sqrt(2.)/(7*np.pi**3)
def df(q, p):
    E = (p**2).sum(1)/2 - (1+(q**2).sum(1))**-0.5
    return A*torch.clamp(-E, 0, np.inf)**3.5
f = df(q, p)
dq, dp = torch.autograd.grad(f, [q, p], torch.ones_like(f))
dq, dp = dq.detach(), dp.detach(); q, p = q.detach().requires_grad_(), p.detach().requires_grad_()
lam, mu = torch.Tensor([1.0]), torch.Tensor([0.0])
a = torch.Tensor([-1.0]); a.requires_grad_()
off = torch.Tensor([0.0])
def phi(x): return a/torch.sqrt(1+(x**2).sum(1)) + off
def stat():   # repo loss with her term switched off
    return P0.get_phi_loss_gradients(phi, [a], q, p, df_dq=dq, df_dp=df_dp_, weight_samples=False, lam=lam, mu=mu, beta1=torch.Tensor([0.0]))[0]
df_dp_ = dp
def pin():    # most charitable reading: (Phi + |v|^2)^2, mean over stars
    return ((phi(q) + (p**2).sum(1))**2).mean()

# 0. does it run on a training-size batch as committed?
try:
    P.get_phi_loss_gradients(phi, [a], q[:1024], p[:1024], df_dq=dq[:1024], df_dp=dp[:1024], weight_samples=False, lam=lam, mu=mu); crash = "runs"
except Exception as e: crash = f"{type(e).__name__}: {str(e)[:70]}"
print("batch 1024 as committed:", crash)

# A. true potential vs -|v|^2 per star
with torch.no_grad(): a.fill_(-1.0); phit = phi(q).numpy(); v2 = (p**2).sum(1).detach().numpy(); r = q.norm(dim=1).detach().numpy()
resid = (phit + v2)
ratio = v2/(-phit)
print("true potential: median |v|^2/(-Phi) = %.2f, 16-84%% = %.2f-%.2f; frac within +-20%% of 1: %.2f" % (np.median(ratio), *np.percentile(ratio, [16, 84]), np.mean(abs(ratio-1) < .2)))
print("true potential: pin term value = %.4f (stationarity loss = %.4f)" % (pin().item(), stat().item()))

# B. amplitude scan
avals = np.arange(-1.5, -0.39, 0.01); S, G = [], []
for v in avals:
    with torch.no_grad(): a.fill_(float(v))
    S.append(stat().item()); G.append(pin().item())
S, G = np.array(S), np.array(G)
mins = {}
for b in (0, 0.1, 1.0, 10.0):
    tot = S + b*G; mins[b] = float(avals[tot.argmin()])
print("argmin amplitude (true = -1):", mins)

# C. constant shift of Phi (gauge transformation)
cs = np.linspace(-2, 2, 81); Sc, Gc = [], []
with torch.no_grad(): a.fill_(-1.0)
for c in cs:
    off.fill_(float(c)); Sc.append(stat().item()); Gc.append(pin().item())
off.fill_(0.0); Sc, Gc = np.array(Sc), np.array(Gc)
print("shift test: stationarity loss range over c in [-2,2] = %.2e; pin term range = %.3f-%.3f, argmin c = %.2f" % (np.ptp(Sc), Gc.min(), Gc.max(), cs[Gc.argmin()]))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
i = np.random.choice(len(r), 3000, replace=False)
sc = ax[0].scatter(-phit[i], v2[i], c=r[i], s=5, cmap="viridis"); ax[0].plot([0, 1], [0, 1], "r--", label=r"constraint: $|v|^2=-\Phi$")
ax[0].set_xlabel(r"$-\Phi_{true}(r)$"); ax[0].set_ylabel(r"$|v|^2$ of star"); ax[0].legend(); plt.colorbar(sc, ax=ax[0], label="r")
ax[0].set_title(f"True Plummer stars: only {100*np.mean(abs(ratio-1)<.2):.0f}% satisfy it (±20%)")
ax[1].plot(cs, Sc/ max(Sc.max(),1e-12) if False else Sc, label="stationarity loss (repo)"); ax[1].plot(cs, Gc, label=r"$(\Phi+|v|^2)^2$ term")
ax[1].axvline(0, c="gray", ls=":"); ax[1].set_xlabel(r"constant shift $c$ in $\Phi\to\Phi+c$"); ax[1].set_ylabel("loss"); ax[1].legend()
ax[1].axvline(cs[Gc.argmin()], c="C1", ls="--"); ax[1].set_title(f"Pin selects c={cs[Gc.argmin()]:.1f}, but true potential has c=0")
for b, col in zip((0, 0.1, 1.0, 10.0), ("k", "C0", "C1", "C3")):
    t = S + b*G; ax[2].plot(avals, t - t.min(), c=col, label=rf"$\beta_1$={b}  (min at a={mins[b]:.2f})")
ax[2].axvline(-1, c="gray", ls=":"); ax[2].set_ylim(0, 0.05); ax[2].set_xlabel("potential amplitude a (true = -1)"); ax[2].set_ylabel("loss - min"); ax[2].legend(fontsize=8)
ax[2].set_title("The term moves the best-fit amplitude")
plt.tight_layout(); plt.savefig("figures/gauge_pin_check.png", dpi=150)
json.dump(dict(crash=crash, med_ratio=float(np.median(ratio)), frac_ok=float(np.mean(abs(ratio-1)<.2)), argmin=mins, shift_argmin=float(cs[Gc.argmin()])), open("gauge_pin_check.json", "w"))
