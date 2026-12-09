"""Summary of entrance_tree.json (p_half and the white-plane column are not meaningful: external cells include the ant's own
trail before rel -8). Per entrance, success paths, distinct words, external constraints (min / max), the
external reads at steps 100-113 on success paths, and failure leaves."""
import json, numpy as np
from collections import Counter
R = json.load(open("entrance_tree.json", encoding="utf-8"))
print("entrance | consistent | success paths | distinct words | n_ext min-max | ext reads 100-113 (min path) | -log2 p_half | white->114")
for k, r in R.items():
    S = r["success"]
    if not S:
        print(f"{k} | {not r['inconsistent']} | 0 | - | - | - | inf | False"); continue
    ne = [p["n_external"] for p in S]; w = len({p["word_22_114"] for p in S})
    m = S[int(np.argmin(ne))]
    late = [e for e in m["external"] if e[0] >= 100]
    print(f"{k} | {not r['inconsistent']} | {len(S)} | {w} | {min(ne)}-{max(ne)} | {late} | {-np.log2(r['p_half']):.1f} | {r['white_plane_reaches_114']}")

print("\nBlack cells needed (external reads that must give L, i.e. a black cell not visited since rel -8):")
print("entrance | min #L over success paths | its L steps | #R on that path | first forced failure step on the white plane")
for k, r in R.items():
    S = r["success"]
    nl = [sum(1 for _, c in p["external"] if c == "L") for p in S]
    j = int(np.argmin(nl)); p = S[j]
    Ls = [s for s, c in p["external"] if c == "L"]
    print(f"{k} | {nl[j]} | {Ls} | {p['n_external'] - nl[j]}")
