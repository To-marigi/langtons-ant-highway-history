"""Exploratory follow-up (§3 sample): forced parts of H2/H3, window thresholds 114/122, double-phase factors."""
import numpy as np
from collections import Counter
from align_sim import CAPW, CAPA
from ke_cert import standard_word
z = np.load("explore_align_s5.npz"); wr = z["wr"]; ar = z["ar"]; M = len(wr)
wl = wr[:, :CAPW, 0]; wa = wr[:, :CAPW, 2]; wc = wr[:, :CAPW, 3]; al = ar[:, :CAPA, 0]
fw = wr[:, CAPW, 0]; fa = ar[:, CAPA, 0]; fc = wr[:, CAPW, 3]
for k, nm in ((1, "B"), (0, "G"), (2, "other")):
    m = (wl >= 100) & (wc == k)
    print(f"{nm} window failures with l >= 100: {int(m.sum())}; l - max a: {Counter((wl[m] - wa[m]).tolist()).most_common(8)}")
mB = (fw >= 100) & (fc == 1)
print("B successes reaching 100: final l - final a:", Counter((fw[mB] - fa[mB]).tolist()).most_common(5))
f104 = wl >= 104
nonB = f104 & (wc != 1)
print(f"H2 non-B part: window failures >= 104 not in B: {int(nonB.sum())}, with max a < 104: {int((nonB & (wa < 104)).sum())} "
      f"({(wa[nonB] < 104).mean():.4f})")
for L in (104, 110, 114, 118, 122, 126):
    kw = (wl >= L).sum(); print(f"window L_att {L}: failures {int(kw)}, p = {M / (M + kw):.4f}")
ka = (al >= 104).sum(); print(f"aligned L_att 104: failures {int(ka)}, p = {M / (M + ka):.4f}")
W = "".join("R" if c == 1 else "L" for c in standard_word()); WW = W * 5
best = 0
for n in range(1, 300):
    seen = set(); dup = False
    for p in range(104):
        f = WW[p:p + n]
        if f in seen: dup = True; break
        seen.add(f)
    if dup: best = n
    else: break
print("longest factor of W occurring at two different phases:", best, "letters")
