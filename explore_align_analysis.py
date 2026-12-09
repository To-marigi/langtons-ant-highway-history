"""Exploratory: window vs aligned decomposition on the §3 sample."""
import numpy as np
from align_sim import CAPW, CAPA
z = np.load("explore_align_s5.npz"); wr = z["wr"]; ar = z["ar"]; info = z["info"]; M = len(info)
wl = wr[:, :CAPW, 0]; wa = wr[:, :CAPW, 2]; wc = wr[:, :CAPW, 3]
al = ar[:, :CAPA, 0]; alw = ar[:, :CAPA, 2]
fw = wr[:, CAPW, 0]; fa = ar[:, CAPA, 0]
print("final window run length min", fw.min(), " final aligned a min", fa.min(), " final a <= l always:", bool((fa <= fw).all()),
      " share final a >= 104:", (fa >= 104).mean())
for L in (52, 104, 156, 208):
    kw = (wl >= L).sum(); ka = (al >= L).sum()
    print(f"L_att {L}: window attempts {kw + M} (failures {kw}), p = {M / (kw + M):.4f};  aligned attempts {ka + M} (failures {ka}), p = {M / (ka + M):.4f}")
f104 = wl >= 104
print("window failures >= 104:", int(f104.sum()), " with max aligned a < 104:", int((f104 & (wa < 104)).sum()),
      f"({(wa[f104] < 104).mean():.4f})", " by entrance class (G,B,other,none):",
      [int((f104 & (wc == k)).sum()) for k in (0, 1, 2, -1)], " of which a<104:", [int((f104 & (wc == k) & (wa < 104)).sum()) for k in (0, 1, 2, -1)])
print("aligned failures >= 104: window length of the containing run (top):", np.unique(alw[al >= 104], return_counts=True))
# §13-type: window runs reaching 100 (failures >= 100 recorded + finals), success = final
for k, nm in ((0, "G"), (1, "B")):
    fails = ((wl >= 100) & (wc == k)).sum(); succ = ((fw >= 100) & (wr[:, CAPW, 3] == k)).sum()
    fa_ = ((wl >= 100) & (wc == k) & (wa >= 100)).sum(); sa_ = ((fw >= 100) & (wr[:, CAPW, 3] == k) & (fa >= 100)).sum()
    print(f"{nm}: window runs reaching 100: success {succ}/{succ + fails} = {succ / (succ + fails):.4f};  "
          f"those also reaching a >= 100: success {sa_}/{sa_ + fa_} = {sa_ / max(sa_ + fa_, 1):.4f}")
# aligned runs reaching 100 overall
fa100 = (al >= 100).sum()
print(f"aligned runs reaching a >= 100: failures {fa100}, success {M} -> p = {M / (M + fa100):.4f}")
