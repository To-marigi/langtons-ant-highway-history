"""Inventory k (greedy repair count; 0 = success, 99 = more than 6) of G runs vs A_birth (s5, first 50,000 orbits)."""
import numpy as np
z = np.load("explore_inventory_50000.npz"); R = z["runs"]; acap = z["acap"]; M = R.shape[0]
oi, si = np.nonzero(R[:, :, 0] != -2); r = R[oi, si]
A = r[:, 1].astype(float); L = r[:, 2]; k = r[:, 3]; gap = acap[oi] - A
f = L < 114
print("G runs reaching 22:", len(r), " failed:", f.sum(), " replay ok:", (r[f, 4] == L[f]).mean())
E = [1000, 1500, 2000, 2500, 3000, 4000, 6000]; b = np.digitize(A, E) - 1; inS = (b >= 0) & (b < 6)
kk = np.where(k == 99, 7, k)
print("k among failures (all A):", {int(v): int(c) for v, c in zip(*np.unique(k[f], return_counts=True))})
for nm, base in (("all runs in [1000,6000)", inS), ("gap >= 1000", inS & (gap >= 1000))):
    print(f"-- {nm}")
    print("   P(k>=1) by bin:", [round(float((kk[base & (b == j)] >= 1).mean()), 3) for j in range(6)])
    print("   P(k>=2) by bin:", [round(float((kk[base & (b == j)] >= 2).mean()), 3) for j in range(6)])
    print("   P(k=99 i.e. >6) by bin:", [round(float((k[base & (b == j)] == 99).mean()), 3) for j in range(6)])
    print("   among failures, mean min(k,7):", [round(float(kk[base & f & (b == j)].mean()), 2) for j in range(6)],
          " n:", [int((base & f & (b == j)).sum()) for j in range(6)])
    for nmv, yv in (("k>=2", (kk >= 2).astype(float)), ("min(k,7)", kk.astype(float))):
        m = base; x = np.log(A[m]); y = yv[m]; g = oi[m]
        bp = np.polyfit(x, y, 1)[0]
        c = np.bincount(g, minlength=M); kp = c[g] >= 2
        xw = (x - (np.bincount(g, x, M) / np.maximum(c, 1))[g])[kp]; yw = (y - (np.bincount(g, y, M) / np.maximum(c, 1))[g])[kp]
        bw = (xw * yw).sum() / (xw * xw).sum()
        print(f"   {nmv} on log A: pooled {bp:.3f}, within-orbit {bw:.3f}, ratio {bw / bp:.2f}")
# early failures: k distribution by failure depth
for lo, hi in ((22, 30), (30, 100), (100, 114)):
    m = f & (L >= lo) & (L < hi)
    print(f"failures {lo}-{hi - 1}: n {m.sum()}, k:", {int(v): int(c) for v, c in zip(*np.unique(k[m], return_counts=True))})
