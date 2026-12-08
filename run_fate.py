"""Exploratory (not preregistered): where is the fate of a legal run decided?
Sample: the hypothesis-generating sample of FINDINGS_2 s5 (200,000 configurations, rng seed 11).

Definitions (legal run, as in attempts.py / ke_lockin.py): windows of the last 10 turns are checked
for t >= 9; a run starts after an illegal window at lastv and its length l = number of legal
windows so far. Its word is the turns lastv-8 .. t (all windows legal).

Pass 1 (per step inside every run, l < LMAX, steps t < T+300):
  read type of the cell read at step t:
    0 fresh  : never visited before,
    1 self   : last read at a time >= lastv-8 (inside the run's own word): the turn is forced
               by the word itself (feasibility = alternation),
    2 old    : visited before the run's word started (debris / earlier trail).
  cnt[l, type] steps, fail[l, type] steps whose window was illegal (= run ends at length l).
  age[legal?0:1, band, age] for 'old' reads; bands l<2, 2<=l<100, 100<=l<113, l>=113.
  Failed runs with l >= LREC are listed (orbit, t_fail, l) for pass 2.
Pass 2: the words of those failed runs (legal part + the illegal letter) are extracted.
Analysis (Python): distinct words; Ke graph class (depth 150) of the last 149 legal letters when
available; extension depth E = longest feasible ten-legal continuation of the legal word
(capped), and the doom point = shortest prefix whose E is finite (< cap).
"""
import sys, json, time
import numpy as np
from numba import njit, prange
from ke_cert import standard_word, code, enumerate_words, graph, sccs, reach_to

LMAX = 4096; LREC = 100; CAPR = 16; NCH = 256; AMAX = 4096
# age of an 'old' read = (lastv-8) - (time of its last read); bin AMAX-1 = initial black never read


@njit(cache=True)
def one(cfg, T, legal, G, g, vis, lastt, cnt, fail, rec, nrec, tturn, tf_want, age):
    """If tf_want >= 0: only record turns into tturn up to tf_want and return (pass 2)."""
    o = G // 2
    g[:, :] = 0; vis[:, :] = 0; lastt[:, :] = -1
    for i in range(25):
        if (cfg >> i) & 1:
            g[o + i // 5 - 2, o + i % 5 - 2] = 1
            vis[o + i // 5 - 2, o + i % 5 - 2] = 0  # initial black cells: "visited" = never read
    DX = (0, 1, 0, -1); DY = (-1, 0, 1, 0)
    x = 0; y = 0; d = 0; cd = 0; lastv = 8; nr = 0
    tend = T + 300 if tf_want < 0 else tf_want + 1
    for t in range(tend):
        lt = lastt[o + y, o + x]
        if lt < 0:
            # never read by the ant; an initial black cell counts as old (it is not fresh white)
            ty = 2 if g[o + y, o + x] == 1 else 0
        elif lt >= lastv - 8:
            ty = 1
        else:
            ty = 2
        if ty == 2:
            ag = AMAX - 1 if lt < 0 else min((lastv - 8) - lt, AMAX - 2)
        else:
            ag = -1
        c = g[o + y, o + x]
        tr = 1 if c == 0 else 0
        if tf_want >= 0:
            tturn[t] = tr
        cd = ((cd << 1) | tr) & 1023
        d = (d + 1) & 3 if c == 0 else (d + 3) & 3
        g[o + y, o + x] = 1 - c
        lastt[o + y, o + x] = t
        if t >= 9 and tf_want < 0:
            l = t - lastv - 1
            li = l if l < LMAX else LMAX - 1
            cnt[li, ty] += 1
            if ag >= 0:
                band = 0 if l < 2 else (1 if l < 100 else (2 if l < 113 else 3))
                age[0 if legal[cd] else 1, band, ag] += 1
            if not legal[cd]:
                fail[li, ty] += 1
                if l >= LREC:
                    if nrec[0] < CAPR:
                        rec[nrec[0], 0] = t; rec[nrec[0], 1] = l; rec[nrec[0], 2] = ty
                    nrec[0] += 1
        if t >= 9 and not legal[cd]:
            lastv = t
        x += DX[d]; y += DY[d]
        if abs(x) > o - 40 or abs(y) > o - 40:
            return -1
    return 0


@njit(parallel=True, cache=True)
def pass1(cfgs, Ts, legal, G, cnt_ch, fail_ch, rec, nrec, bad, age_ch):
    M = cfgs.size
    for ch in prange(NCH):
        g = np.zeros((G, G), np.uint8); vis = np.zeros((G, G), np.uint8)
        lastt = np.full((G, G), -1, np.int64); tt = np.zeros(1, np.uint8)
        for i in range(ch, M, NCH):
            r = one(cfgs[i], Ts[i], legal, G, g, vis, lastt, cnt_ch[ch], fail_ch[ch], rec[i], nrec[i], tt, -1, age_ch[ch])
            if r < 0: bad[i] = 1


@njit(cache=True)
def pass2(cfg, T, legal, G, tf):
    g = np.zeros((G, G), np.uint8); vis = np.zeros((G, G), np.uint8)
    lastt = np.full((G, G), -1, np.int64)
    cnt = np.zeros((1, 3), np.int64); fl = np.zeros((1, 3), np.int64)
    rec = np.zeros((1, 3), np.int64); nr = np.zeros(1, np.int64)
    tt = np.zeros(tf + 1, np.uint8); age = np.zeros((2, 4, AMAX), np.int64)
    one(cfg, T, legal, G, g, vis, lastt, cnt, fl, rec, nr, tt, tf, age)
    return tt


@njit(cache=True)
def ext_depth(word, legal, cap):
    """Longest feasible ten-legal continuation (in letters, <= cap) of `word` (+1/-1 turns, all of
    whose windows are legal and which is feasible). Feasibility: successive reads of a cell alternate."""
    n = word.size; S = 2 * (n + cap) + 5; off = n + cap + 2
    grid = np.zeros((S, S), np.int8)
    DX = (0, 1, 0, -1); DY = (1, 0, -1, 0)
    x = 0; y = 0; q = 0; cd = 0
    for i in range(n):
        t = word[i]
        grid[off + y, off + x] = t
        cd = ((cd << 1) | (1 if t == 1 else 0)) & 1023
        q = (q + t) & 3; x += DX[q]; y += DY[q]
    xs = np.zeros(cap + 1, np.int64); ys = np.zeros(cap + 1, np.int64); qs = np.zeros(cap + 1, np.int64)
    cds = np.zeros(cap + 1, np.int64); saved = np.zeros(cap + 1, np.int8); choice = np.zeros(cap + 1, np.int64)
    xs[0] = x; ys[0] = y; qs[0] = q; cds[0] = cd
    r = 0; best = 0
    while True:
        if r == cap:
            return cap
        c = choice[r]
        if c >= 2:
            if r == 0: break
            r -= 1; grid[off + ys[r], off + xs[r]] = saved[r]; continue
        choice[r] = c + 1
        t = 1 if c == 0 else -1
        nc = ((cds[r] << 1) | (1 if t == 1 else 0)) & 1023
        if n + r + 1 >= 10 and not legal[nc]: continue
        last = grid[off + ys[r], off + xs[r]]
        if last == t: continue
        saved[r] = last; grid[off + ys[r], off + xs[r]] = t
        cds[r + 1] = nc; qs[r + 1] = (qs[r] + t) & 3
        xs[r + 1] = xs[r] + DX[qs[r + 1]]; ys[r + 1] = ys[r] + DY[qs[r + 1]]
        r += 1; choice[r] = 0
        if r > best: best = r
    return best


def ke_classes(legal):
    out = np.zeros((40000, 150), np.int8); md = np.full(151, -10**9, np.int64)
    m = enumerate_words(150, legal, out, md)
    ws = ["".join('R' if v == 1 else 'L' for v in row) for row in out[:m]]
    verts, succ = graph(ws)
    cyc = []
    for c in sccs(verts, succ):
        cs = set(c); ie = sum(1 for u in c for v in succ[u] if v in cs)
        if len(c) > 1 or ie > 0: cyc.append(cs)
    Wc = next(c for c in cyc if len(c) == 104); Tc = next(c for c in cyc if len(c) == 24)
    Hc = next(c for c in cyc if len(c) == 366)
    rw = reach_to(Wc, verts, succ)
    cls = {}
    for v in verts:
        cls[v] = ("W" if v in Wc else "T" if v in Tc else "H" if v in Hc else
                  "acyc->W" if v in rw else "acyc-dead")
    return cls


if __name__ == "__main__":
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    CAPE = 400
    W = standard_word()
    legal = np.zeros(1024, np.bool_)
    for c in {code((W + W)[i:i + 10]) for i in range(104)}: legal[c] = True
    T = np.load("trans_n5.npy").astype(np.int64)
    rng = np.random.default_rng(11)
    cf = rng.choice(T.size, 200000, replace=False).astype(np.int64)[:M]   # s5 sample (prefix if M<200000)
    Ts = T[cf]
    cnt_ch = np.zeros((NCH, LMAX, 3), np.int64); fail_ch = np.zeros((NCH, LMAX, 3), np.int64)
    rec = np.zeros((M, CAPR, 3), np.int64); nrec = np.zeros((M, 1), np.int64); bad = np.zeros(M, np.int64)
    age_ch = np.zeros((NCH, 2, 4, AMAX), np.int64)
    t0 = time.time()
    pass1(cf, Ts, legal, 1024, cnt_ch, fail_ch, rec, nrec, bad, age_ch)
    cnt = cnt_ch.sum(0); fail = fail_ch.sum(0); age = age_ch.sum(0)
    print(f"pass1 {M} orbits {time.time()-t0:.0f}s; edge {int(bad.sum())}; rec overflow {int((nrec[:,0]>CAPR).sum())}", flush=True)

    # pass 2: words of failed runs with l >= LREC
    t0 = time.time()
    recs = []
    for i in np.nonzero(nrec[:, 0])[0]:
        k = min(int(nrec[i, 0]), CAPR)
        tf_max = int(rec[i, :k, 0].max())
        tt = pass2(cf[i], Ts[i], legal, 1024, tf_max)
        for j in range(k):
            tf, l, ty = (int(v) for v in rec[i, j])
            w = tt[tf - l - 9: tf + 1]          # legal word (l+9 letters) + illegal letter
            recs.append((int(i), tf, l, ty, "".join('R' if b else 'L' for b in w)))
    print(f"pass2 {len(recs)} failed runs (l>={LREC}) {time.time()-t0:.0f}s", flush=True)

    cls = ke_classes(legal)
    ext_cache = {}
    def E(s):
        if s not in ext_cache:
            ext_cache[s] = int(ext_depth(np.array([1 if ch == 'R' else -1 for ch in s], np.int64), legal, CAPE))
        return ext_cache[s]
    out = []
    for (i, tf, l, ty, w) in recs:
        wl = w[:-1]
        c149 = cls.get(wl[-149:]) if len(wl) >= 149 else None
        e = E(wl)
        # doom point: shortest prefix (>= 10 letters) with finite extension depth (< CAPE)
        lo, hi = 10, len(wl)
        if e >= CAPE: doom = None
        else:
            while lo < hi:
                mid = (lo + hi) // 2
                if E(wl[:mid]) < CAPE: hi = mid
                else: lo = mid + 1
            doom = lo
        out.append(dict(orbit=i, cfg=int(cf[i]), T=int(Ts[i]), t_fail=tf, l=l, read_type=ty,
                        ke_class=c149, ext=e, doom_len=doom, word=w))
    print(f"analysis {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(f"run_fate_{M}.npz", cnt=cnt, fail=fail, bad=bad, nrec=nrec[:, 0], age=age)
    with open(f"run_fate_{M}_failed.jsonl", "w", encoding="utf-8") as f:
        for r in out: f.write(json.dumps(r) + "\n")
