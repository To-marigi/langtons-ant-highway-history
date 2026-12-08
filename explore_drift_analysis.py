"""Exploratory analysis of explore_drift_200000.npz (s5 sample): survival curves of good-entrance runs by A-bin,
failure depth (failed runs only), within-orbit vs pooled slopes, cohort (A_cap) x bin table, D = 4077 cases."""
import json
import numpy as np
z = np.load("explore_drift_200000.npz"); runs = z["runs"]; nr = z["nr"]; acap = z["acap"]
M = runs.shape[0]
oi, si = np.nonzero(runs[:, :, 0] != -2)
A = runs[oi, si, 0].astype(float); L = runs[oi, si, 1].astype(int); Acap = acap[oi].astype(float)
print("good runs reaching 22:", len(A), " reached 114:", int((L == 114).sum()), " unfinished(-1):", int((L < 0).sum()))
E = [1000, 1500, 2000, 2500, 3000, 4000, 6000]
bins = np.digitize(A, E) - 1   # 0..5 inside
out = {}
ells = list(range(22, 115))
S = {}
for b in range(6):
    m = bins == b; n = m.sum()
    S[b] = np.array([(L[m] >= l).mean() if True else 0 for l in ells])   # L>=l : survived to length l (failed at >= l or reached 114)
    print(f"bin {E[b]}-{E[b+1]} n={n}  S(30)={S[b][8]:.3f} S(50)={S[b][28]:.3f} S(70)={S[b][48]:.3f} S(90)={S[b][68]:.3f} S(100)={S[b][78]:.3f} S(114)={S[b][92]:.3f}")
# where does the drift live: log S(l) bin5 - bin0 as function of l
dl = np.log(S[5]) - np.log(S[0])
print("log S_bin6 - log S_bin1 by l (every 4):", [(ells[i], round(float(dl[i]), 3)) for i in range(0, len(ells), 4)])
# hazard increments
haz = {b: -np.diff(np.log(S[b])) for b in range(6)}
dh = haz[5] - haz[0]
top = np.argsort(-np.abs(dh))[:12]
print("largest hazard differences (l, h_bin1, h_bin6):", [(ells[i], round(float(haz[0][i]), 4), round(float(haz[5][i]), 4)) for i in sorted(top)])
# conditional on failure: P(depth >= l0 | failure) by bin
fail = L < 114
for l0 in (40, 50, 60, 70, 80, 90, 100):
    print(f"P(depth>={l0} | fail) by bin:", [round(float((L[(bins == b) & fail] >= l0).mean()), 4) for b in range(6)])
print("mean failure depth by bin:", [round(float(L[(bins == b) & fail].mean()), 2) for b in range(6)])
# within-orbit vs pooled slope of failure depth on log A_birth (failed runs, A in [1000, 6000))
m = fail & (bins >= 0) & (bins < 6)
x = np.log(A[m]); y = L[m].astype(float); g = oi[m]
bp = np.polyfit(x, y, 1)[0]
# demean within orbit (orbits with >= 2 such runs)
cnt = np.bincount(g, minlength=M); keep = cnt[g] >= 2
xs = np.bincount(g, x, M) / np.maximum(cnt, 1); ys = np.bincount(g, y, M) / np.maximum(cnt, 1)
xw = (x - xs[g])[keep]; yw = (y - ys[g])[keep]
bw = (xw * yw).sum() / (xw * xw).sum()
print(f"failure depth ~ log A: pooled slope {bp:.3f}, within-orbit slope {bw:.3f}, ratio {bw / bp:.3f}; runs {m.sum()}, in orbits with >=2: {keep.sum()} ({len(np.unique(g[keep]))} orbits)")
# same with indicator depth >= l0 for a few l0
for l0 in (60, 90, 100):
    y2 = (L[m] >= l0).astype(float); bp2 = np.polyfit(x, y2, 1)[0]
    ys2 = np.bincount(g, y2, M) / np.maximum(cnt, 1); yw2 = (y2 - ys2[g])[keep]
    bw2 = (xw * yw2).sum() / (xw * xw).sum()
    print(f"  1[depth>={l0}]: pooled {bp2:.4f}, within {bw2:.4f}, ratio {bw2 / bp2 if bp2 else float('nan'):.3f}")
# cohort x bin: cohorts by A_cap
C = [1000, 2000, 3000, 4000, 6000, 10**9]
print("mean failure depth, rows = A_cap cohort, cols = A_birth bin (n in parentheses)")
for c in range(len(C) - 1):
    row = []
    for b in range(6):
        mm = fail & (bins == b) & (Acap >= C[c]) & (Acap < C[c + 1])
        row.append(f"{L[mm].mean():6.2f}({mm.sum()})" if mm.sum() >= 30 else "     -      ")
    print(f"  A_cap {C[c]}-{C[c+1]}: " + " ".join(row))
print("survival P(114|22) by cohort x bin (all good runs; final success included)")
for c in range(len(C) - 1):
    row = []
    for b in range(6):
        mm = (bins == b) & (Acap >= C[c]) & (Acap < C[c + 1])
        row.append(f"{(L[mm] == 114).mean():.3f}({mm.sum()})" if mm.sum() >= 30 else "     -      ")
    print(f"  A_cap {C[c]}-{C[c+1]}: " + " ".join(row))
# D = 4077 cases
odd = z["odd"]; nodd = z["nodd"]; idx = np.nonzero(nodd)[0]
print("D=4077 failures:", int(nodd.sum()), "orbits", len(idx))
cf = z["cfg"]; T = z["T"]
from collections import Counter
print(" T values (top):", Counter(T[idx].tolist()).most_common(5))
print(" t_fail values (top):", Counter(odd[idx, 0, 0].tolist()).most_common(5))
print(" lt (previous read time) values (top):", Counter(odd[idx, 0, 2].tolist()).most_common(5))
fam = np.load("family_n5.npy")
print(" families:", len(set(fam[cf[idx]].tolist())), " cfg examples:", cf[idx][:5].tolist(), " T:", T[idx][:5].tolist())

# --- near-capture effect and the early-failure indicator away from capture (added after the first pass)
gap = Acap - A
print("failure depth of failed good runs by A_cap - A_birth:")
for lo, hi in ((0, 25), (25, 50), (50, 100), (100, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 10**9)):
    mm = fail & (gap >= lo) & (gap < hi)
    print(f"  gap {lo}-{hi}: n {mm.sum()}, mean depth {L[mm].mean():.2f}, P(depth<30) {(L[mm] < 30).mean():.3f}, P(depth>=60) {(L[mm] >= 60).mean():.3f}")
for G0 in (200, 500, 1000):
    far = fail & (gap >= G0) & (bins >= 0)
    print(f"far from capture (gap >= {G0}): failed good runs {far.sum()}")
    print("   P(depth<30 | fail) by bin:", [round(float((L[far & (bins == b)] < 30).mean()), 4) for b in range(6)],
          " n:", [int((far & (bins == b)).sum()) for b in range(6)])
    print("   mean depth by bin:", [round(float(L[far & (bins == b)].mean()), 2) for b in range(6)])
    x = np.log(A[far]); g2 = oi[far]
    for nm, yv in (("1[depth<30]", (L[far] < 30).astype(float)), ("depth", L[far].astype(float))):
        bp = np.polyfit(x, yv, 1)[0]
        c2 = np.bincount(g2, minlength=M); k2 = c2[g2] >= 2
        xs2 = np.bincount(g2, x, M) / np.maximum(c2, 1); ys2 = np.bincount(g2, yv, M) / np.maximum(c2, 1)
        xw2 = (x - xs2[g2])[k2]; yw2 = (yv - ys2[g2])[k2]
        bw = (xw2 * yw2).sum() / (xw2 * xw2).sum()
        print(f"   {nm}: pooled slope {bp:.4f}, within-orbit {bw:.4f}, ratio {bw / bp:.3f} (orbits with >=2: {len(np.unique(g2[k2]))})")
    print("   P(depth<30 | fail), rows A_cap cohort, cols bin:")
    for c in range(len(C) - 1):
        row = []
        for b in range(6):
            mm = far & (bins == b) & (Acap >= C[c]) & (Acap < C[c + 1])
            row.append(f"{(L[mm] < 30).mean():.3f}({mm.sum()})" if mm.sum() >= 100 else "      -      ")
        print(f"     A_cap {C[c]}-{C[c+1]}: " + " ".join(row))

# --- (added) denominator and bias direction of the leftover near-capture effect
print("unfinished (L=-1):", int((L < 0).sum()))
early = (L >= 0) & (L < 30)
inb = bins >= 0
for G0 in (500, 1000, 2000):
    far = inb & (gap >= G0) & (L >= 0)
    print(f"gap >= {G0}: good runs reaching 22 {far.sum()}, of which reached 114 {int((far & (L == 114)).sum())}")
    print("   P(depth<30 | reached 22) by bin:", [round(float(early[far & (bins == b)].mean()), 4) for b in range(6)])
    x = np.log(A[far]); yv = early[far].astype(float); g2 = oi[far]
    bp = np.polyfit(x, yv, 1)[0]
    c2 = np.bincount(g2, minlength=M); k2 = c2[g2] >= 2
    xs2 = np.bincount(g2, x, M) / np.maximum(c2, 1); ys2 = np.bincount(g2, yv, M) / np.maximum(c2, 1)
    xw2 = (x - xs2[g2])[k2]; yw2 = (yv - ys2[g2])[k2]
    bw = (xw2 * yw2).sum() / (xw2 * xw2).sum()
    print(f"   all-runs denominator: pooled {bp:.4f}, within {bw:.4f}, ratio {bw / bp:.3f}")
print("P(depth<30 | fail), rows gap band, cols bin  (bias direction of residual near-capture effect):")
for lo, hi in ((0, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 10**9)):
    row = []
    for b in range(6):
        mm = fail & (L >= 0) & (bins == b) & (gap >= lo) & (gap < hi)
        row.append(f"{(L[mm] < 30).mean():.3f}({mm.sum()})" if mm.sum() >= 100 else "      -      ")
    print(f"   gap {lo}-{hi}: " + " ".join(row))
# share of within-orbit pairs: is gap correlated with A inside an orbit? (later run => smaller gap)
far = inb & (gap >= 1000) & fail & (L >= 0)
g2 = oi[far]; c2 = np.bincount(g2, minlength=M); k2 = c2[g2] >= 2
x = np.log(A[far]); gg = np.log(gap[far])
xw2 = (x - (np.bincount(g2, x, M) / np.maximum(c2, 1))[g2])[k2]; gw = (gg - (np.bincount(g2, gg, M) / np.maximum(c2, 1))[g2])[k2]
print("within-orbit corr(log A, log gap), gap>=1000 failures:", round(float((xw2 * gw).sum() / np.sqrt((xw2**2).sum() * (gw**2).sum())), 3))

# --- (added) numbers consistent with PREREG_drift.md: S = A_birth in [1000, 6000), e = 1[l_end < 30] over ALL runs reaching 22
print("=== prereg-consistent numbers ===")
inS = (bins >= 0) & (bins < 6)
def slopes(m, yv):
    x = np.log(A[m]); g2 = oi[m]
    bp = np.polyfit(x, yv, 1)[0]
    c2 = np.bincount(g2, minlength=M); k2 = c2[g2] >= 2
    xw2 = (x - (np.bincount(g2, x, M) / np.maximum(c2, 1))[g2])[k2]; yw2 = (yv - (np.bincount(g2, yv, M) / np.maximum(c2, 1))[g2])[k2]
    bw = (xw2 * yw2).sum() / (xw2 * xw2).sum()
    return bp, bw, bw / bp, int(m.sum()), len(np.unique(g2[k2]))
print("all good runs reaching 22 in [1000,6000):", int(inS.sum()))
print("P(e) over all runs by gap band (A_birth in [1000,6000)):")
for lo, hi in ((0, 25), (25, 50), (50, 100), (100, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 10**9)):
    mm = inS & (gap >= lo) & (gap < hi)
    print(f"  gap {lo}-{hi}: n {mm.sum()}, P(e) {early[mm].mean():.3f}, reached 114 {int((mm & (L == 114)).sum())}")
for G0 in (500, 1000, 2000):
    m = inS & (gap >= G0)
    for thr in ((30, 26, 40) if G0 == 1000 else (30,)):
        e2 = ((L[m] < thr)).astype(float)
        bp, bw, r, n, no = slopes(m, e2)
        print(f"gap>={G0} thr {thr}: n {n}, reached 114 {int((m & (L == 114)).sum())}, orbits>=2 {no}: pooled {bp:.4f} within {bw:.4f} ratio {r:.3f}")
    print("   P(e) by bin:", [round(float(early[m & (bins == b)].mean()), 4) for b in range(6)], " n:", [int((m & (bins == b)).sum()) for b in range(6)])
    mf = m & (L < 114)
    bp, bw, r, n, no = slopes(mf, L[mf].astype(float))
    print(f"   mean failure depth (failed only): pooled {bp:.3f} within {bw:.3f} ratio {r:.3f}")
for G0 in (200,):
    mf = inS & (gap >= G0) & (L < 114)
    bp, bw, r, n, no = slopes(mf, L[mf].astype(float))
    print(f"gap>={G0} mean failure depth: pooled {bp:.3f} within {bw:.3f} ratio {r:.3f}")
m = inS & (gap >= 1000)
print("cohort x bin on S (gap>=1000), P(e) over all runs:")
for c in range(len(C) - 1):
    row = []
    for b in range(6):
        mm = m & (bins == b) & (Acap >= C[c]) & (Acap < C[c + 1])
        row.append(f"{early[mm].mean():.3f}({mm.sum()})" if mm.sum() >= 100 else "      -      ")
    print(f"   A_cap {C[c]}-{C[c+1]}: " + " ".join(row))
print("gap band x bin, P(e) over all runs:")
for lo, hi in ((0, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 10**9)):
    row = []
    for b in range(6):
        mm = inS & (bins == b) & (gap >= lo) & (gap < hi)
        row.append(f"{early[mm].mean():.3f}({mm.sum()})" if mm.sum() >= 100 else "      -      ")
    print(f"   gap {lo}-{hi}: " + " ".join(row))
