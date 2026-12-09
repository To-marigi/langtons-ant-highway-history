"""Code check of entrance_tree.json against the recorded runs of the s5 sample (explore_geom_{B,G}.npz): every recorded
run that reaches length 114 must follow one of the enumerated success words (letters at steps 22..114), and every
recorded failure must end at a step that the tree lists as a failure leaf. Also: how the observed successes spread
over the enumerated words."""
import json, numpy as np
from collections import Counter
PRE = 60
T = json.load(open("entrance_tree.json", encoding="utf-8"))
words = {k.split()[1]: {p["word_22_114"]: i for i, p in enumerate(v["success"])} for k, v in T.items()}
fails = {k.split()[1]: set(v["fail_steps"]["forced"]) | set(v["fail_steps"]["external"]) for k, v in T.items()}
for fn, cls in (("explore_geom_B.npz", 1), ("explore_geom_G.npz", 0)):
    z = np.load(fn); R = z["runs"]; L = z["lets"]
    sel = np.nonzero(R[:, 0] == cls)[0]
    ok = bad = fok = fbad = 0; use = Counter()
    for r in sel:
        e = np.binary_repr((int(R[r, 3]) << 15) | int(R[r, 4]), 30).replace("1", "R").replace("0", "L")
        if R[r, 1] == 114:
            w = "".join("R" if c else "L" for c in L[r, PRE + 22:PRE + 115])
            if w in words[e]: ok += 1; use[(e, words[e][w])] += 1
            else: bad += 1
        elif R[r, 1] >= 21:
            if R[r, 1] + 1 in fails[e]: fok += 1
            else: fbad += 1
    print(f"{fn}: successes in the tree {ok}, not in the tree {bad}; failures at a listed leaf step {fok}, not listed {fbad}")
    per = Counter(); top = Counter()
    for (e, i), c in use.items(): per[e] += 1
    print("   success words actually used per entrance:", dict(per))
    for e in per:
        cs = sorted([c for (ee, i), c in use.items() if ee == e], reverse=True)
        print(f"   {e}: {len(T[('G ' if cls == 0 else 'B ') + e]['success'])} enumerated, {len(cs)} used, top shares {[round(c / sum(cs), 3) for c in cs[:3]]}")
