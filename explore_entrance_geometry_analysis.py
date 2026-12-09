"""Analysis of explore_geom_{B,G}.npz (s5 sample, exploratory).
Relative time rel = time - lastv: the word starts at rel = -8, run step s is rel = s, the failing read is at rel = l_end + 1.
Letter 1 = R = white read. The colour a cell has when read equals the letter of its previous visit (R -> left black).
"""
import numpy as np
from collections import Counter, defaultdict

PRE = 60
DX = (0, 1, 0, -1); DY = (-1, 0, 1, 0)


def path(le, n):
    x = y = d = 0; P = np.zeros((n, 2), np.int64)
    for i in range(n):
        P[i] = (x, y)
        d = (d + 1) & 3 if le[i] == 1 else (d + 3) & 3
        x += DX[d]; y += DY[d]
    return P


def prev_visits(P):
    """previous index with the same position (-1 if none in the window)"""
    last = {}; pv = np.full(len(P), -1, np.int64)
    for i, p in enumerate(map(tuple, P)):
        pv[i] = last.get(p, -1); last[p] = i
    return pv


def analyse(fn, cls, label, maxruns=None):
    z = np.load(fn); R = z["runs"]; L = z["lets"]
    sel = np.nonzero(R[:, 0] == cls)[0]
    if maxruns: sel = sel[:maxruns]
    ent = (R[sel, 3].astype(np.int64) << 15) | R[sel, 4]
    print(f"\n===== {label}: runs {len(sel)}, success {(R[sel, 1] == 114).mean():.4f}")
    bad_cons = 0; tot_cons = 0
    expo = []; rows = []
    words = defaultdict(Counter)
    for k, r in enumerate(sel):
        lend = R[r, 1]; Dfail = R[r, 2]
        n = PRE + lend + 2 if lend < 114 else PRE + 115          # letters up to the failing read / the 114th window
        le = L[r, :n]
        P = path(le, n); pv = prev_visits(P)
        # consistency: colour at a read = letter of the previous visit, i.e. 1 - le[i] == le[pv[i]]
        m = pv >= 0; tot_cons += m.sum(); bad_cons += int(((1 - le[m]) != le[pv[m]]).sum())
        # in-run reads (rel >= 1) whose previous visit (in the window) is before the word start (rel < -8)
        relv = np.arange(n) - PRE
        ex = [(int(relv[i]), int(relv[pv[i]])) for i in range(PRE + 1, n) if pv[i] >= 0 and relv[pv[i]] < -8]
        expo.append(ex)
        words[int(ent[k])][bytes(le[PRE - 8:n])] += 1
        rows.append((int(ent[k]), int(lend), int(Dfail), ex))
    print(f"   consistency of colour = letter of previous visit: {tot_cons - bad_cons}/{tot_cons}")
    # exposure before length 114
    has = np.array([len(e) > 0 for e in expo]); succ = np.array([r[1] == 114 for r in rows])
    print(f"   runs with an in-run read of a cell last visited before the word start (within {PRE} steps): {has.mean():.4f}")
    first = Counter(e[0] for e in expo if e)
    print("   first such read (step s, previous visit rel'), top:", first.most_common(8))
    print(f"   P(success | such a read exists) {succ[has].mean() if has.any() else float('nan'):.4f}, "
          f"P(success | none) {succ[~has].mean() if (~has).any() else float('nan'):.4f}")
    # failing read: was it such a read?
    fl = np.array([r[1] < 114 for r in rows])
    fex = np.array([any(e[0] == r[1] + 1 for e in ex) for r, ex in zip(rows, expo)])
    print(f"   failed runs: {fl.sum()}, failing read is a re-read of a pre-word cell: {fex[fl].mean() if fl.any() else float('nan'):.4f}")
    Dc = Counter(r[2] for r in rows if r[1] < 114)
    print("   failing read D = lastv - previous read (top):", Dc.most_common(6))
    return rows, words


def per_entrance(rows, label):
    """for each entrance: the steps and pre-word partners of exposed reads, and success by the pre-word letter"""
    by = defaultdict(list)
    for r in rows: by[r[0]].append(r)
    print(f"\n----- {label}: per entrance (entrance runs >= 100)")
    for e, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        if len(rs) < 100: continue
        succ = np.mean([r[1] == 114 for r in rs])
        c = Counter(x[0] for r in rs for x in r[3][:1])
        print(f"   {np.binary_repr(e, 30).replace('1', 'R').replace('0', 'L')}: runs {len(rs)}, success {succ:.3f}; "
              f"first exposed read (top): {c.most_common(3)}")


rowsB, wordsB = analyse("explore_geom_B.npz", 1, "B runs reaching 22")
per_entrance(rowsB, "B")
rowsG, wordsG = analyse("explore_geom_G.npz", 0, "G runs reaching 22 (first 20,000 orbits)")
per_entrance(rowsG, "G")
# determinism of the continuation: per entrance, do runs that reach far share one word?
for nm, W in (("B", wordsB), ("G", wordsG)):
    agree = []
    for e, c in W.items():
        if sum(c.values()) < 100: continue
        longest = max(c, key=len)
        ok = sum(v for w, v in c.items() if longest[:len(w) - 1] == w[:-1])   # same letters up to (not incl.) the end letter
        agree.append(ok / sum(c.values()))
    print(f"{nm}: share of runs whose word (up to the end) agrees with the longest word of their entrance, per entrance:",
          [round(a, 3) for a in agree])
