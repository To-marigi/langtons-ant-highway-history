"""For each entrance, the one success word that the recorded runs use (entrance_tree_check): is it the highway word,
and what external reads (step, required letter) does it need? G vs B."""
import json, numpy as np
from collections import Counter
from ke_cert import standard_word
PRE = 60
T = json.load(open("entrance_tree.json", encoding="utf-8"))
W = standard_word()
WS = {i: "".join(m[c] for c in W) * 4 for i, m in enumerate(({1: "R", -1: "L"}, {1: "L", -1: "R"}))}
WW = None
used = {}
for fn, cls in (("explore_geom_B.npz", 1), ("explore_geom_G.npz", 0)):
    z = np.load(fn); R = z["runs"]; L = z["lets"]
    for r in np.nonzero((R[:, 0] == cls) & (R[:, 1] == 114))[0]:
        e = np.binary_repr((int(R[r, 3]) << 15) | int(R[r, 4]), 30).replace("1", "R").replace("0", "L")
        used[("G " if cls == 0 else "B ") + e] = "".join("R" if c else "L" for c in L[r, PRE + 22:PRE + 115])
print("entrance | used word = highway continuation | #success words | external reads on the used word: total, L (black), at 100-113 | L steps")
for k, v in T.items():
    e = k.split()[1]
    full = e + used[k] if k in used else None
    hw = full is not None and any(full in v for v in WS.values())
    if k not in used:
        print(f"{k} | (no recorded success) | {len(v['success'])}"); continue
    p = [q for q in v["success"] if q["word_22_114"] == used[k]][0]
    ext = p["external"]; Ls = [s for s, c in ext if c == "L"]; late = [(s, c) for s, c in ext if s >= 100]
    print(f"{k} | {hw} | {len(v['success'])} | {len(ext)}, {len(Ls)}, {late} | {Ls}")
