"""Exploratory checks for FINDINGS_2 s11: (a) Ke-graph fate of every distinct failed word (l>=104);
(Importing ke_lemmas re-runs its checks; their output appears first in entrance_check.log)
(b) longest overlap of entrance / modal failed words with W^inf, T^inf, A^inf (=U^inf phase), B;
(c) join with the s5 records (orbit, run length) -> non-highway flag vs entrance class."""
import json, collections as C
import numpy as np
from ke_cert import standard_word, code, enumerate_words, graph, sccs, reach_to
from ke_lemmas import T_, A_, B_, U_

W = standard_word(); legal = np.zeros(1024, np.bool_)
for c in {code((W + W)[i:i + 10]) for i in range(104)}: legal[c] = True
Ws = "".join('R' if v == 1 else 'L' for v in W)
out = np.zeros((40000, 150), np.int8); md = np.full(151, -10**9, np.int64)
m = enumerate_words(150, legal, out, md)
verts, succ = graph(["".join('R' if v == 1 else 'L' for v in row) for row in out[:m]])
cyc = []
for c in sccs(verts, succ):
    cs = set(c); ie = sum(1 for u in c for v in succ[u] if v in cs)
    if len(c) > 1 or ie > 0: cyc.append(cs)
Wc = next(c for c in cyc if len(c) == 104); Tc = next(c for c in cyc if len(c) == 24); Hc = next(c for c in cyc if len(c) == 366)
rW, rT, rH = reach_to(Wc, verts, succ), reach_to(Tc, verts, succ), reach_to(Hc, verts, succ)
vlist = sorted(verts)

def fate(w):
    if len(w) > 149: vs = [w[-149:]]
    else:
        import bisect
        i = bisect.bisect_left(vlist, w); vs = []
        while i < len(vlist) and vlist[i].startswith(w): vs.append(vlist[i]); i += 1
    if not vs: return "no-149-extension"
    if len(vs) == 1 and len(w) > 149:
        v = vs[0]
        return "W" if v in Wc else "T" if v in Tc else "H" if v in Hc else ("acyc->W" if v in rW else "acyc-dead")
    rw = any(v in rW for v in vs); rh = any(v in rH for v in vs); rt = any(v in rT for v in vs)
    return "can-reach:" + ",".join(k for k, b in (("W", rw), ("T", rt), ("H", rh)) if b) if (rw or rh or rt) else "dead-only"

fails = [json.loads(l) for l in open("run_fate_200000_failed.jsonl", encoding="utf-8")]
f104 = [r for r in fails if r["l"] >= 104]
cache = {}
for r in f104:
    w = r["word"][:-1]
    if w not in cache: cache[w] = fate(w)
    r["fate"] = cache[w]
print("(a) distinct failed legal words (l>=104):", len(cache))
print("    fate counts (runs):", dict(C.Counter(r["fate"] for r in f104)))
print("    fate by read type:", {k: dict(C.Counter(r["fate"] for r in f104 if r["read_type"] == k)) for k in (0, 1, 2)})

def overlap(w, per):
    P = per * (len(w) // len(per) + 3); best = 0
    for i in range(len(w)):
        lo, hi = best + 1, len(w) - i
        while lo <= hi:
            mid = (lo + hi) // 2
            if w[i:i + mid] in P: best = mid; lo = mid + 1
            else: hi = mid - 1
    return best

rows = json.load(open("entrance_words.json", encoding="utf-8"))
print("(b) longest common factor with W^inf / T^inf / A^inf / B (letters)")
for r in rows[:24]:
    e = r["entrance"]; fw = [f["word"][:-1] for f in f104 if f["word"].startswith(e)]
    mw = C.Counter(fw).most_common(1)[0][0] if fw else None
    s = f"  p={r['p_success']:.3f} n={r['success']+r['fail_l_ge_100']:6d} {e} entr W{overlap(e, Ws)} T{overlap(e, T_)} A{overlap(e, A_)}"
    if mw: s += f" | modal failed ({len(mw)}): W{overlap(mw, Ws)} T{overlap(mw, T_)} A{overlap(mw, A_)} B{overlap(mw, B_ + B_)}"
    print(s)

a = np.load("attempts_200000.npz"); runs = a["runs"]; info = a["info"]
ent = {}
for r in fails: ent[(r["orbit"], r["l"], r["t_fail"])] = r["word"][:30]
good = {r["entrance"] for r in rows if r["p_success"] >= 0.9}; bad = {r["entrance"] for r in rows if r["p_success"] <= 0.1}
byorb = C.defaultdict(list)
for r in f104: byorb[r["orbit"]].append(r)
tab = C.Counter(); miss = 0
for i, lst in byorb.items():
    s5 = sorted([(int(runs[i, j, 0]), int(runs[i, j, 3])) for j in range(info[i, 0]) if runs[i, j, 0] >= 104])
    mine = sorted(lst, key=lambda r: r["t_fail"])
    if [l for l, _ in s5] != sorted(r["l"] for r in mine): miss += 1; continue
    # same orbit, same multiset of lengths; match by length order in time is not stored in s5 -> match by length
    pool = C.defaultdict(list)
    for l, nh in s5: pool[l].append(nh)
    for r in mine:
        nh = pool[r["l"]].pop()
        e = r["word"][:30]
        tab[("nonhw" if nh else "hw", "good" if e in good else "bad" if e in bad else "other")] += 1
print("(c) s5 join: orbits with mismatched length lists", miss)
print("    (s5 type, entrance class) counts:", dict(tab))
