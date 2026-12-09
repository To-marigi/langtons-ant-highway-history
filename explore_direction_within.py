"""Exploratory (s5, explore_hyp_geom_200000.npz): within-orbit slope of the inward indicator (cos > 0) vs log A_birth,
on failed G runs with gap = A_cap - A_birth >= 1000 (A_cap = A_birth of the orbit's run that reached 114; orbits whose
capture run is not recorded are dropped), A_birth in [1000, 6000).  Orbit bootstrap (300)."""
import numpy as np
z = np.load("explore_hyp_geom_200000.npz"); RR = z["runs"]; N = RR.shape[0]
orb = np.repeat(np.arange(N), RR.shape[1]); R = RR.reshape(-1, 12); k = R[:, 0] >= 0; R = R[k]; orb = orb[k]
acap = np.full(N, -1); s = R[:, 2] == 114; acap[orb[s]] = R[s, 1]
print(f"orbits with a recorded capture run: {(acap >= 0).sum()} / {N}")
for G in (500, 1000, 2000):
    m = (acap[orb] >= 0) & (R[:, 2] != 114) & (acap[orb] - R[:, 1] >= G) & (R[:, 1] >= 1000) & (R[:, 1] < 6000)
    r = R[m]; o = orb[m]; uo, oi = np.unique(o, return_inverse=True); x = np.log(r[:, 1].astype(float)); y = (r[:, 5] > 0).astype(float)
    cell = np.unique(oi * 64 + r[:, 0], return_inverse=True)[1]
    def sl(g, w):
        ww = w[oi]; n = g.max() + 1; sw = np.maximum(np.bincount(g, ww, n), 1e-12)
        dx = x - (np.bincount(g, ww * x, n) / sw)[g]; dy = y - (np.bincount(g, ww * y, n) / sw)[g]
        return (ww * dx * dy).sum() / (ww * dx * dx).sum()
    rng = np.random.default_rng(8); WB = [rng.multinomial(uo.size, np.ones(uo.size) / uo.size).astype(float) for _ in range(300)]
    for nm, g in (("entrance FE (pooled)", r[:, 0]), ("within orbit", oi), ("within orbit x entrance", cell)):
        e = sl(g, np.ones(uo.size)); bs = np.array([sl(g, w) for w in WB])
        print(f"  gap >= {G}: n {m.sum():6d}, inward share {y.mean():.3f}; {nm:24s} {e:+.4f} [{np.quantile(bs,.025):+.4f},{np.quantile(bs,.975):+.4f}]")
