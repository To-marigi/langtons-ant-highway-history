"""Exploratory: Ke-graph (depth 150) fate of each entrance word and of the modal failed word.
fate(w) = number of 149-letter vertices with prefix w (or the vertex w[-149:]) and how many of them reach
the W (highway), T and H components. Needs run_fate_200000_failed.jsonl and entrance_words.json."""
import sys, json, collections as C

import numpy as np
from ke_cert import standard_word, code, enumerate_words, graph, sccs, reach_to
W = standard_word(); legal = np.zeros(1024, np.bool_)
for c in {code((W + W)[i:i + 10]) for i in range(104)}: legal[c] = True
out = np.zeros((40000, 150), np.int8); md = np.full(151, -10**9, np.int64)
m = enumerate_words(150, legal, out, md)
ws = ["".join('R' if v == 1 else 'L' for v in row) for row in out[:m]]
verts, succ = graph(ws)
cyc = []
for c in sccs(verts, succ):
    cs = set(c); ie = sum(1 for u in c for v in succ[u] if v in cs)
    if len(c) > 1 or ie > 0: cyc.append(cs)
Wc = next(c for c in cyc if len(c) == 104); Tc = next(c for c in cyc if len(c) == 24); Hc = next(c for c in cyc if len(c) == 366)
rW, rT, rH = reach_to(Wc, verts, succ), reach_to(Tc, verts, succ), reach_to(Hc, verts, succ)
# words of length 150 = edges; a run word w (len n<149) is a prefix-compatible... use: vertices v whose
# (149-letter) string has w as a SUFFIX? No: future of w. Run words are feasible ten-legal from their own start,
# so w + continuation (len 149) is itself a vertex string (enumeration starts at the origin, translation invariant).
pref = C.defaultdict(list)
def fate(w):
    vs = [v for v in verts if v.startswith(w)] if len(w) <= 149 else [w[-149:]]
    if not vs: return None
    return dict(n=len(vs), W=sum(v in rW for v in vs), T=sum(v in rT for v in vs), H=sum(v in rH for v in vs),
                none=sum(not (v in rW or v in rT or v in rH) for v in vs))
rows = json.load(open("entrance_words.json", encoding="utf-8"))
fails = [json.loads(l) for l in open("run_fate_200000_failed.jsonl", encoding="utf-8")]
res=[]
for r in rows:
    e = r['entrance']
    fw = [f['word'][:-1] for f in fails if f['word'].startswith(e)]
    fe = fate(e); fl = fate(C.Counter(fw).most_common(1)[0][0]) if fw else None
    res.append(dict(r, fate_entrance=fe, fate_modal_failed_word=fl))
    print(f"{r['p_success']:.3f} s={r['success']:6d} f={r['fail_l_ge_100']:5d} {e} entr:{fe} modal-failed:{fl}", flush=True)
json.dump(res, open("entrance_fate.json", "w", encoding="utf-8"), indent=1)
