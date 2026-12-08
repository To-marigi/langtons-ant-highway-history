"""Exploratory: first 30 letters (entrance) of the final (successful) legal run of every orbit of the
s5 sample, to tabulate failure vs success per entrance word for runs reaching l >= 100."""
import numpy as np, json, collections as C
from numba import njit, prange
from run_fate import one, NCH
from ke_cert import standard_word, code

@njit(parallel=True, cache=True)
def succ_words(cfgs, Ts, lastv, legal, G, out):
    M = cfgs.size
    for ch in prange(NCH):
        g = np.zeros((G, G), np.uint8); vis = np.zeros((G, G), np.uint8)
        lastt = np.full((G, G), -1, np.int64)
        cnt = np.zeros((1, 3), np.int64); fl = np.zeros((1, 3), np.int64)
        rec = np.zeros((1, 3), np.int64); nr = np.zeros(1, np.int64)
        tt = np.zeros(400000, np.uint8)
        for i in range(ch, M, NCH):
            one(cfgs[i], Ts[i], legal, G, g, vis, lastt, cnt, fl, rec, nr, tt, lastv[i] + 40, np.zeros((2, 4, 4096), np.int64))
            for j in range(48): out[i, j] = tt[lastv[i] - 8 + j]

if __name__ == "__main__":
    W = standard_word(); legal = np.zeros(1024, np.bool_)
    for c in {code((W + W)[i:i + 10]) for i in range(104)}: legal[c] = True
    a = np.load("attempts_200000.npz"); cf = a["cfg"]; T = a["T"]; lv = a["info"][:, 3].copy()
    assert T.max() + 300 < 400000
    out = np.zeros((cf.size, 48), np.uint8)
    succ_words(cf, T, lv, legal, 1024, out)
    sw = ["".join('R' if b else 'L' for b in row[:30]) for row in out]
    fails = [json.loads(l) for l in open("run_fate_200000_failed.jsonl", encoding="utf-8")]
    fw = [r["word"][:30] for r in fails if r["l"] >= 100]
    cs = C.Counter(sw); cfw = C.Counter(fw)
    keys = sorted(set(cs) | set(cfw), key=lambda k: -(cs[k] + cfw[k]))
    rows = [dict(entrance=k, success=cs[k], fail_l_ge_100=cfw[k],
                 p_success=cs[k] / (cs[k] + cfw[k])) for k in keys]
    json.dump(rows, open("entrance_words.json", "w", encoding="utf-8"), indent=1)
    print("distinct entrances: successes", len(cs), " failures(l>=100)", len(cfw), " union", len(keys))
    for r in rows[:30]: print(r)
