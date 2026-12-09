"""Analysis of explore_counterfactual.py outputs (s5 sample, exploratory).
Outcome of a flip = end length of THIS run (fail length, or 114). Any changed read inside the run alters its word, so
"breaking" a successful run and whitening are forced by the definition and are not analysed here.
The entrance (30 letters from lastv - 8) covers run steps 1-21; a flip first read at step >= 22 keeps the entrance."""
import glob
import numpy as np


def load(files, cls):
    rr, FF, GG = [], [], []
    base = 0
    for f in files:
        z = np.load(f); R = z["runs"]; fl = z["fl"]; nfl = np.minimum(z["nfl"], fl.shape[1]); M = R.shape[0]
        oi, si = np.nonzero((R[:, :, 5] != -2) & (R[:, :, 1] == cls))
        key = np.full((M, R.shape[1]), -1, np.int64); key[oi, si] = base + np.arange(len(oi))
        fo = np.repeat(np.arange(M), nfl); fi = np.concatenate([np.arange(n) for n in nfl]) if nfl.sum() else np.zeros(0, int)
        F = fl[fo, fi]; k = key[fo, F[:, 0]]; ok = k >= 0
        F = F[ok].copy(); F[:, 0] = k[ok]
        rr.append(R[oi, si]); FF.append(F); GG.append(z["grd"][oi, si]); base += len(oi)
    return np.concatenate(rr), np.concatenate(FF), np.concatenate(GG)


def flip_tables(r, F, label, bands):
    lend = r[:, 3]; idx = F[:, 0]; D = F[:, 1]; s = F[:, 2]; dist = F[:, 3]; isf = F[:, 4]; lf = F[:, 5]
    for nm, lo, hi in bands:
        runs_m = (lend >= lo) & (lend < hi); m = runs_m[idx]
        if not m.any(): continue
        resc = m & (lf == 114)
        print(f"== {label}, failures {nm}: runs {runs_m.sum()}, rescuable by one flip {(r[runs_m, 8] > 0).mean():.4f}")
        print(f"   flips {m.sum()}, rescuing {resc.sum()}")
        # first-read step of rescuers, around the entrance boundary
        e = resc & (s <= 21); k = resc & (s >= 22)
        print(f"   rescuers that change the entrance (first read at step <= 21): {e.sum()}  keep it (>= 22): {k.sum()}")
        v, c = np.unique(s[resc], return_counts=True); o = np.argsort(-c)[:8]
        print("   first-read step of rescuers (top):", [(int(v[i]), int(c[i])) for i in o])
        for nm2, mm in (("change entrance", e), ("keep entrance", k)):
            if mm.any():
                v, c = np.unique(np.where(D[mm] < 0, -1, np.minimum(D[mm], 999)), return_counts=True); o = np.argsort(-c)[:6]
                print(f"   {nm2}: D of rescuers (top; -1 fresh, 999 = >=999):", [(int(v[i]), round(c[i] / c.sum(), 3)) for i in o],
                      f" failing cell share {isf[mm].mean():.3f}, median distance {np.median(dist[mm]):.0f}")
        fm = m & (isf == 1)
        v, c = np.unique(np.where(D[fm] < 0, -1, np.minimum(D[fm], 999)), return_counts=True); o = np.argsort(-c)[:4]
        print(f"   flipping the failing cell: rescue rate {(lf[fm] == 114).mean():.4f}, mean extra length {(lf[fm] - lend[idx[fm]]).mean():.1f};"
              f" failing cell D (top): {[(int(v[i]), round(c[i] / c.sum(), 3)) for i in o]}")
        rs = runs_m & (r[:, 10] != -2)
        if rs.any():
            print(f"   first rescuing flip checked to length 400: still legal at 400 {(r[rs, 10] == 400).mean():.4f} (n {rs.sum()})")


zg = sorted(glob.glob("explore_cf_good_0_10000.npz"))
r, F, _ = load(zg, 0)
print("G targets:", len(r), " replay mismatches:", int((r[:, 5] != r[:, 3]).sum()), " flip records", len(F))
flip_tables(r, F, "G", (("22-29", 22, 30), ("30-99", 30, 100), ("100-112", 100, 113)))
# §14 question without a new run: early failures 22-29, can a flip at steps 22-29 (entrance kept) push the end to >= 30?
lend = r[:, 3]; idx = F[:, 0]; s = F[:, 2]; isf = F[:, 4]; lf = F[:, 5]
m = (lend[idx] < 30)
for nm, mm in (("failing cell", m & (isf == 1)), ("other cells first read at 22-29", m & (isf == 0) & (s >= 22)),
               ("cells first read at 1-21 (entrance changes)", m & (s <= 21))):
    print(f"early failures, flip {nm}: flips {mm.sum()}, P(end >= 30) {(lf[mm] >= 30).mean():.4f}, P(114) {(lf[mm] == 114).mean():.4f}")
ear = lend < 30
anyk = np.zeros(len(r), bool); anyk[idx[m & (s >= 22) & (lf >= 30)]] = True
print(f"early failures with at least one entrance-keeping flip that reaches >= 30: {anyk[ear].mean():.4f} of {ear.sum()}")

zb = sorted(glob.glob("explore_cf_bad_*_50000.npz"))
rb, Fb, grd = load(zb, 1)
print("\nB targets (reached 100):", len(rb), " replay mismatches:", int((rb[:, 5] != rb[:, 3]).sum()),
      " succeeded:", int((rb[:, 3] == 114).sum()), " flip records", len(Fb))
flip_tables(rb, Fb, "B", (("100-112", 100, 113),))
fb_ = rb[:, 3] < 114
k = rb[fb_, 9]
print("greedy k (k=1 exact; 2,3 greedy upper bounds; 99 greedy found none within 4):", {int(v): int(c) for v, c in zip(*np.unique(k, return_counts=True))})
nk1 = fb_ & (rb[:, 9] != 1)
print(f"not rescued by one flip: {nk1.sum()}; exhaustive pair found: {(rb[nk1, 11] == 1).sum()}, none: {(rb[nk1, 11] == 0).sum()}")
for kk in (2, 3, 99):
    mm = fb_ & (rb[:, 9] == kk)
    print(f"   greedy {kk}: n {mm.sum()}, exhaustive pair found {(rb[mm, 11] == 1).mean():.3f}")
