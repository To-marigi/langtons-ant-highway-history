"""Exploratory (s5, explore_hyp_geom_200000.npz), A_birth in [1000, 6000): does the inward/outward split (global
direction vs centroid) carry information beyond local density?  Stratify by local measures (deciles) and compare
success of inward vs outward runs within strata; and the converse (density effect within inward / outward)."""
import numpy as np
z = np.load("explore_hyp_geom_200000.npz"); RR = z["runs"]; N = RR.shape[0]
R = RR.reshape(-1, 12); R = R[(R[:, 0] >= 0) & (R[:, 1] >= 1000) & (R[:, 1] < 6000)]
j, A, lend, nmis, fq, cos, dist, fa, ba, per, v21, rg = R.T
succ = lend == 114; inw = cos > 0
for nm, v in (("21x21 visited", v21 / 441), ("fwd 15x15 visited", fa / 225), ("back 15x15 visited", ba / 225)):
    q = np.quantile(v, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q, v, side="right") - 1, 0, 9)
    print(f"\n== strata: deciles of {nm} ==  decile: range, P(inward), success outward | inward")
    for k in range(10):
        m = b == k
        si = succ[m & inw].mean() if (m & inw).sum() >= 30 else float("nan")
        print(f"  {k}: [{q[k]:.2f},{q[k+1]:.2f}]  {inw[m].mean():.3f}   {succ[m & ~inw].mean():.3f} | {si:.3f}  (n_in {int((m & inw).sum())})")
# 2-way: fwd-box decile x 21x21 decile, inward share and success
print("\n== within-stratum inward effect, strata = (fwd decile x 21x21 decile x entrance), weighted by inward runs ==")
qa = np.quantile(fa, np.linspace(0, 1, 11)); qb = np.quantile(v21, np.linspace(0, 1, 11))
ba_ = np.clip(np.searchsorted(qa, fa, side="right") - 1, 0, 9); bb_ = np.clip(np.searchsorted(qb, v21, side="right") - 1, 0, 9)
cell = (ba_ * 10 + bb_) * 15 + j
d = []; w = []
for c in np.unique(cell):
    m = cell == c
    if (m & inw).sum() >= 5 and (m & ~inw).sum() >= 5:
        d.append(succ[m & ~inw].mean() - succ[m & inw].mean()); w.append((m & inw).sum())
print(f"  outward - inward success, matched on local density and entrance: {np.average(d, weights=w):.3f} "
      f"(cells {len(d)}, inward runs covered {int(sum(w))} / {int(inw.sum())}); raw difference {succ[~inw].mean() - succ[inw].mean():.3f}")
# fraction of variance: how well does inward predict mines beyond density? kill type by direction
for nm, m in (("outward", ~inw), ("inward", inw)):
    mm = m & (nmis > 0)
    print(f"  {nm}: P(>=1 mine) {np.mean(nmis[m] > 0):.3f}, mean mines {nmis[m].mean():.2f}, kill white-needed {np.mean(fq[mm] == 1):.3f}")
