"""Exploratory: (a) cross-check of the s5 echo pass with the s15-design flip record (explore_cf_bad_0_50000.npz):
flipping the failing-read cell, when it is a candidate (Delta <= K), gives tau == 0 iff the recorded flip reached 114;
(b) G successes: re-read layer by Delta; (c) B failures: tau == 0 share by Delta (R layer)."""
import numpy as np, glob
from explore_echo_analysis import load, K
files = sorted(glob.glob("explore_echo_*_10000.npz"))
R, V = load(files)
key = {(int(R[i, 0]), int(R[i, 1])): i for i in range(len(R))}
z = np.load("explore_cf_bad_0_50000.npz"); cfg = z["cfg"]; runs = z["runs"]; fl = z["fl"]; nfl = np.minimum(z["nfl"], fl.shape[1])
vv = {}
for row in V:
    if row[10] == 1: vv[(int(row[0]), int(row[1]))] = row
n = mis = notcand = 0
for i in range(cfg.size):
    for f in range(nfl[i]):
        r, D, s1, dist, isf, lf = fl[i, f]
        if isf != 1: continue
        t0 = runs[i, r, 0]; end = runs[i, r, 3]
        if not (100 <= end <= 112): continue
        q = key.get((int(cfg[i]), int(t0)))
        if q is None: continue
        if D < 0 or D > K or (q, int(D)) not in vv: notcand += 1; continue
        n += 1; mis += int((vv[(q, int(D))][6] == 0) != (lf == 114))
print(f"(a) failing-cell flips compared {n}, mismatches {mis}; failing cell not a candidate {notcand}")
v = V[V[:, 10] == 1]; be = R[v[:, 0], 4]; cl = R[v[:, 0], 2]; sr = v[:, 4]
endb = np.where(be == 114, 113, be)
lay = np.full(len(v), 3); lay[(sr >= 1) & (sr <= 21)] = 0; lay[(sr >= 22) & (sr <= endb + 1)] = 1; lay[sr > endb + 1] = 2
print("(b) G success: Delta -> candidates, share E, share R, share N")
gs = (cl == 0) & (be == 114)
for lo, hi in ((0, 9), (9, 14), (14, 21), (21, 31), (31, 46), (46, 61)):
    m = gs & (v[:, 1] >= lo) & (v[:, 1] < hi)
    print(f"   Delta [{lo},{hi}): {int(m.sum())}, E {np.mean(lay[m]==0):.3f}, R {np.mean(lay[m]==1):.3f}, N {np.mean(lay[m]==3):.3f}")
print("(c) B fail: Delta -> R-layer flips, tau==0 share")
bf = (cl == 1) & (be >= 100) & (be <= 112) & (lay == 1)
for D in sorted(set(v[bf, 1].tolist())):
    m = bf & (v[:, 1] == D)
    if m.sum() >= 30: print(f"   Delta {D}: {int(m.sum())}, tau==0 {np.mean(v[m,6]==0):.3f}")
print("== hypothesis statistics (flips) ==")
gr = (cl == 0) & (be == 114) & (lay == 1) & (v[:, 5] < 114) & (v[:, 6] >= 0)
rec = v[gr, 6] - v[gr, 5]
print(f"H1 broken G success, recovery < 200: {int((rec < 200).sum())} / {len(rec)} = {np.mean(rec < 200):.4f}")
bs = bf & (v[:, 6] == 0)
h2 = np.isin(v[bs, 1], (9, 13, 17))
print(f"H2 B fail R-layer tau==0 flips with Delta in 9,13,17: {int(h2.sum())} / {int(bs.sum())} = {h2.mean():.4f}")
m3 = gs & (v[:, 1] >= 9) & (v[:, 1] <= 13)
print(f"H3 G success Delta 9-13 candidates in R layer: {int((lay[m3] == 1).sum())} / {int(m3.sum())} = {np.mean(lay[m3] == 1):.4f}; E {np.mean(lay[m3] == 0):.4f}")
