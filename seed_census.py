"""Exploratory (not preregistered), seed 1: census of legal-run births. Sample: s5 sample (seed 11).

Definitions follow run_fate.py (FINDINGS_2 s11). Word start s0 = lastv-8; run start = lastv+1.
Per orbit, for every run:
  * A_birth = explored area at the run start; A-bins EDGES.
  * entrance = first 30 letters of the word (known when l reaches 21); index into the 54 entrances of
    entrance_words.json, else 'other'. births[bin, idx] counts runs reaching l >= 21.
  * fresh reads among the first 30 word letters (frontier test); baseline: all chaos steps (t < T)
    per A-bin.
  * seed (runs reaching l >= 100): the cells read for the first time inside the window
    s0 .. min(t_end, s0+121) whose last read is before s0 (fresh, old-white, old-black), identified
    by the sequence (step offset k, state) -> 64-bit hash. The window path is a function of these
    cells' states (other reads are self reads, forced by the word), so the hash identifies the
    window's 'seed pattern'. Also n_fresh, n_old, n_old_black and the smallest age of an old read.
    Since a turn is R exactly when the cell is white, the word fixes every colour; the hash adds only
    which first-read cells were fresh vs previously visited (the visited mask).
    rec fields: hash, n_fresh, n_old, n_old_black, min_age, A_birth, l_fail (-1 = reached 113), t_end,
    entrance index, number of old cells with k >= 10 and age <= 9, smallest age among old cells
    with k >= 10. The code's l == 21 / l == 113 are lengths 22 / 114 in the convention of s11.
  * agh[outcome (0 reached 114, 1 failed at 100..112), entrance, k<10 / k>=10, white / black, age bin]:
    age bin b = floor(log2(age)) (age 1 -> 0), last bin = initial black never read.
  * f30[:, 2:4]: fresh reads among the 30 steps before s0 (frontier test outside the word).
Exposure per bin: new cells visited at t < T.
"""
import sys, json, time
import numpy as np
from numba import njit, prange

EDGES = np.array([0, 250, 500, 1000, 1500, 2000, 2500, 3000, 4000, 6000, 1 << 40], np.int64)
NB = EDGES.size - 1; NCH = 256; CAPS = 16; RING = 256; WIN = 122; AGEB = 24


@njit(cache=True)
def abin(a):
    for b in range(NB):
        if a < EDGES[b + 1]: return b
    return NB - 1


@njit(cache=True)
def eidx(code, codes):
    lo = 0; hi = codes.size
    while lo < hi:
        m = (lo + hi) // 2
        if codes[m] < code: lo = m + 1
        else: hi = m
    if lo < codes.size and codes[lo] == code: return lo
    return codes.size


@njit(cache=True)
def one(cfg, T, legal, codes, G, g, lastt, births, f30, steps, fsteps, expo, rec, nrec, agh):
    o = G // 2
    g[:, :] = 0; lastt[:, :] = -1
    for i in range(25):
        if (cfg >> i) & 1: g[o + i // 5 - 2, o + i % 5 - 2] = 1
    DX = (0, 1, 0, -1); DY = (-1, 0, 1, 0)
    rlt = np.zeros(RING, np.int64); rst = np.zeros(RING, np.int64); rfr = np.zeros(RING, np.int64)
    x = 0; y = 0; d = 0; cd = 0; h = np.uint64(0); lastv = 8; area = 0; a_birth = 0; nf30 = 0; cur_e = -1
    for t in range(T + 300):
        if t == lastv + 1: a_birth = area; cur_e = -1
        lt = lastt[o + y, o + x]; c = g[o + y, o + x]
        fresh = 1 if (lt < 0 and c == 0) else 0
        rlt[t % RING] = lt; rst[t % RING] = 0 if fresh else (1 if c == 0 else 2); rfr[t % RING] = fresh
        if t < T:
            b = abin(area); steps[b] += 1; fsteps[b] += fresh
        if lt < 0 and t < T: expo[abin(area)] += 1   # first visit (initial black cells included)
        if lt < 0: area += 1
        tr = 1 if c == 0 else 0
        cd = ((cd << 1) | tr) & 1023
        h = (h << np.uint64(1)) | np.uint64(tr)
        d = (d + 1) & 3 if c == 0 else (d + 3) & 3
        g[o + y, o + x] = 1 - c; lastt[o + y, o + x] = t
        ill = t >= 9 and not legal[cd]
        if t >= 9:
            l = t - lastv - 1
            s0 = lastv - 8
            if l == 21 and not ill:
                code = np.int64((h >> np.uint64(1)) & np.uint64((1 << 30) - 1))
                cur_e = eidx(code, codes)
            if l == 21 and not ill and lastv + 1 <= T + 50:
                nf30 = 0
                for k in range(30): nf30 += rfr[(s0 + k) % RING]
                e = cur_e
                births[abin(a_birth), e] += 1; f30[abin(a_birth), 0] += nf30; f30[abin(a_birth), 1] += 30
                if s0 >= 30:
                    nb30 = 0
                    for k in range(1, 31): nb30 += rfr[(s0 - k) % RING]
                    f30[abin(a_birth), 2] += nb30; f30[abin(a_birth), 3] += 30
            end = (ill and l >= 100) or ((not ill) and l == 113)
            if end and nrec[0] < CAPS:
                tend = t if t < s0 + WIN else s0 + WIN - 1
                hh = np.uint64(1469598103934665603); nfr = 0; nold = 0; nob = 0; mina = 1 << 40; nrecent = 0; mina10 = 1 << 40
                oc = 1 if ill else 0
                for k in range(tend - s0 + 1):
                    j = (s0 + k) % RING
                    if rlt[j] < s0:
                        st = rst[j]
                        hh = (hh ^ np.uint64(k * 4 + st + 1)) * np.uint64(1099511628211)
                        if st == 0: nfr += 1
                        else:
                            nold += 1
                            if st == 2: nob += 1
                            if rlt[j] >= 0 and s0 - rlt[j] < mina: mina = s0 - rlt[j]
                            if rlt[j] < 0: ab = AGEB - 1
                            else:
                                ab = 0; aa = s0 - rlt[j]
                                while aa > 1 and ab < AGEB - 2:
                                    aa >>= 1; ab += 1
                            agh[oc, cur_e, 0 if k < 10 else 1, st - 1, ab] += 1
                            if k >= 10 and rlt[j] >= 0:
                                if s0 - rlt[j] <= 9: nrecent += 1
                                if s0 - rlt[j] < mina10: mina10 = s0 - rlt[j]
                r = nrec[0]
                rec[r, 0] = np.int64(hh >> np.uint64(1)); rec[r, 1] = nfr; rec[r, 2] = nold; rec[r, 3] = nob
                rec[r, 4] = mina; rec[r, 5] = a_birth; rec[r, 6] = l if ill else -1; rec[r, 7] = t; rec[r, 8] = cur_e; rec[r, 9] = nrecent; rec[r, 10] = mina10
                nrec[0] += 1
            elif end:
                nrec[0] += 1
        if ill: lastv = t
        x += DX[d]; y += DY[d]
        if abs(x) > o - 40 or abs(y) > o - 40: return -1
    return 0


@njit(parallel=True, cache=True)
def run_all(cfgs, Ts, legal, codes, G, births, f30, steps, fsteps, expo, rec, nrec, bad, agh):
    for ch in prange(NCH):
        g = np.zeros((G, G), np.uint8); lastt = np.full((G, G), -1, np.int64)
        for i in range(ch, cfgs.size, NCH):
            if one(cfgs[i], Ts[i], legal, codes, G, g, lastt, births[ch], f30[ch], steps[ch], fsteps[ch],
                   expo[ch], rec[i], nrec[i], agh[ch]) < 0:
                bad[i] = 1


if __name__ == "__main__":
    from ke_cert import standard_word, code
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    W = standard_word(); legal = np.zeros(1024, np.bool_)
    for c in {code((W + W)[i:i + 10]) for i in range(104)}: legal[c] = True
    ent = json.load(open("entrance_words.json", encoding="utf-8"))
    enc = lambda s: int("".join('1' if ch == 'R' else '0' for ch in s), 2)
    codes = np.array(sorted(enc(r["entrance"]) for r in ent), np.int64)
    T = np.load("trans_n5.npy").astype(np.int64)
    rng = np.random.default_rng(11)
    cf = rng.choice(T.size, 200000, replace=False).astype(np.int64)[:M]; Ts = T[cf]
    NE = codes.size + 1
    births = np.zeros((NCH, NB, NE), np.int64); f30 = np.zeros((NCH, NB, 4), np.int64)
    steps = np.zeros((NCH, NB), np.int64); fsteps = np.zeros((NCH, NB), np.int64); expo = np.zeros((NCH, NB), np.int64)
    rec = np.full((M, CAPS, 11), -2, np.int64)
    agh = np.zeros((NCH, 2, NE, 2, 2, AGEB), np.int64); nrec = np.zeros((M, 1), np.int64); bad = np.zeros(M, np.int64)
    t0 = time.time()
    run_all(cf, Ts, legal, codes, 1024, births, f30, steps, fsteps, expo, rec, nrec, bad, agh)
    print(f"{M} orbits {time.time()-t0:.0f}s; edge {int(bad.sum())}; rec overflow {int((nrec[:,0]>CAPS).sum())}", flush=True)
    np.savez_compressed(f"seed_census_{M}.npz", births=births.sum(0), f30=f30.sum(0), steps=steps.sum(0),
                        fsteps=fsteps.sum(0), expo=expo.sum(0), rec=rec, nrec=nrec[:, 0], codes=codes,
                        edges=EDGES, cfg=cf, T=Ts, agh=agh.sum(0))
