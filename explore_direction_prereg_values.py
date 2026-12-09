"""Exploratory values on s5 (explore_hyp_geom_200000.npz) for the thresholds of PREREG_direction.md.
Population: G runs on the main path at 22, A_birth in [1000, 6000).  Family bootstrap (1000)."""
import numpy as np
z = np.load("explore_hyp_geom_200000.npz"); RR = z["runs"]; cfg = z["cfg"]; N = RR.shape[0]
orb = np.repeat(np.arange(N), RR.shape[1]); R = RR.reshape(-1, 12); k = (R[:, 0] >= 0) & (R[:, 1] >= 1000) & (R[:, 1] < 6000)
R = R[k]; orb = orb[k]
fam = np.load("family_n5.npy")[cfg[orb]]; fu, fi = np.unique(fam, return_inverse=True); F = fu.size
j = R[:, 0]; A = R[:, 1].astype(float); succ = (R[:, 2] == 114).astype(float); inw = (R[:, 5] > 0).astype(float); x = np.log(A)
lo = A < 1500; hi = A >= 3000
def fe(y, m, w):
    ww = w[fi[m]]; g = j[m]; xx = x[m]; yy = y[m]; sw = np.maximum(np.bincount(g, ww, 15), 1e-12)
    dx = xx - (np.bincount(g, ww * xx, 15) / sw)[g]; dy = yy - (np.bincount(g, ww * yy, 15) / sw)[g]
    return (ww * dx * dy).sum() / (ww * dx * dx).sum()
def stats(w):
    ww = w[fi]; mean = lambda y, m: (ww[m] * y[m]).sum() / ww[m].sum()
    p1, p4 = mean(inw, lo), mean(inw, hi)
    so1, si1 = mean(succ, lo & (inw == 0)), mean(succ, lo & (inw == 1))
    S1, S4 = mean(succ, lo), mean(succ, hi)
    Sst = (1 - p4) * so1 + p4 * si1
    # entrance-standardised version: per-entrance decomposition weighted by the entrance's runs in both bins
    num = den = 0.0
    for e in range(15):
        l, h = lo & (j == e), hi & (j == e)
        if ww[l & (inw == 1)].sum() == 0 or ww[h].sum() == 0: continue
        q1, q4 = mean(inw, l), mean(inw, h); o1, i1 = mean(succ, l & (inw == 0)), mean(succ, l & (inw == 1))
        wt = min(ww[l].sum(), ww[h].sum())
        num += wt * ((1 - q1) * o1 + q1 * i1 - ((1 - q4) * o1 + q4 * i1)); den += wt * (mean(succ, l) - mean(succ, h))
    return dict(H1=fe(inw, np.ones(len(R), bool), w), H2=(S1 - Sst) / (S1 - S4), H2std=num / den,
                H3=fe(succ, inw == 0, w), H4=mean(succ, inw == 1), outward_succ=mean(succ, inw == 0),
                p1=p1, p4=p4, S1=S1, S4=S4)
e = stats(np.ones(F)); rng = np.random.default_rng(7)
bs = [stats(np.bincount(rng.integers(0, F, F), minlength=F).astype(float)) for _ in range(1000)]
print(f"runs {len(R)}, families {F}, inward runs {int(inw.sum())}")
for kk in e:
    v = np.array([b[kk] for b in bs]); print(f"  {kk:12s} {e[kk]:+.4f} [{np.quantile(v,.025):+.4f}, {np.quantile(v,.975):+.4f}]")
