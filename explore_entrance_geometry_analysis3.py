"""Runs reaching length 100 (s5): share with an exposed read (cell last visited before the word start, within 60 steps)
at steps 100..113, by class; and the letter at rel -9 for the two B entrances whose exposed read comes from rel -9."""
import numpy as np
from explore_entrance_geometry_analysis import path, prev_visits, PRE   # (importing re-runs that module's report)
for fn, cls, nm in (("explore_geom_B.npz", 1, "B"), ("explore_geom_G.npz", 0, "G")):
    z = np.load(fn); R = z["runs"]; L = z["lets"]
    sel = np.nonzero((R[:, 0] == cls) & (R[:, 1] >= 100))[0]
    late = []; succ = []
    for r in sel:
        lend = R[r, 1]; n = PRE + lend + 2 if lend < 114 else PRE + 115
        le = L[r, :n]; P = path(le, n); pv = prev_visits(P); relv = np.arange(n) - PRE
        late.append(any(pv[i] >= 0 and relv[pv[i]] < -8 for i in range(PRE + 100, n))); succ.append(lend == 114)
    late = np.array(late); succ = np.array(succ)
    print(f"{nm}: runs reaching 100 {len(sel)}; with an exposed read at steps 100-113: {late.mean():.4f}; "
          f"success with {succ[late].mean() if late.any() else float('nan'):.4f}, without {succ[~late].mean():.4f}")
z = np.load("explore_geom_B.npz"); R = z["runs"]; L = z["lets"]
for e in ("LLRLLRRRRLLRRRRLLRLLRRRRLLRLLR", "LLRLLRRRRLLRRRRLLRLLRRRRLLRLRR"):
    code = int(e.replace("R", "1").replace("L", "0"), 2)
    m = (R[:, 0] == 1) & (((R[:, 3].astype(np.int64) << 15) | R[:, 4]) == code)
    v = L[m, PRE - 9]
    print(e, "B runs reaching 22:", m.sum(), " letter at rel -9: R", int((v == 1).sum()), " L", int((v == 0).sum()))
