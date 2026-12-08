"""Exploratory (not preregistered), s5 sample: preparation of step 2 (within-orbit change vs composition).
Per orbit, every good-entrance run (frozen G of PREREG_fate.md, cut 8) reaching length 22 is recorded with
A_birth and its end length l_end (failure length, or 114 if it reached length 114). Also A_cap (area at T).
Also the failures at l = 100..112 with D = lastv - (previous read of the failing cell) == 4077 are listed.
"""
import json, time
import numpy as np
from numba import njit, prange
from fate_confirm import tables, member

CAP = 160; NCH = 256


@njit(cache=True)
def one(cfg, T, legal, good, G, g, lastt, runs, nr, acap, odd, nodd):
    o = G // 2
    g[:, :] = 0; lastt[:, :] = -1
    for i in range(25):
        if (cfg >> i) & 1: g[o + i // 5 - 2, o + i % 5 - 2] = 1
    DX = (0, 1, 0, -1); DY = (-1, 0, 1, 0)
    x = 0; y = 0; d = 0; cd = 0; h = np.uint64(0); lastv = 8; area = 0; a_birth = 0; isg = False; slot = -1
    mask = np.uint64((1 << 30) - 1)
    for t in range(T + 300):
        if t == lastv + 1: a_birth = area; isg = False; slot = -1
        if t == T: acap[0] = area
        lt = lastt[o + y, o + x]; c = g[o + y, o + x]
        if lt < 0: area += 1
        tr = 1 if c == 0 else 0
        cd = ((cd << 1) | tr) & 1023
        h = (h << np.uint64(1)) | np.uint64(tr)
        d = (d + 1) & 3 if c == 0 else (d + 3) & 3
        g[o + y, o + x] = 1 - c; lastt[o + y, o + x] = t
        if t >= 9:
            ill = not legal[cd]
            l = t - lastv - 1
            if not ill and l == 21:
                code = np.int64((h >> np.uint64(1)) & mask)
                if member(code, good) and lastv + 1 <= T + 50:
                    if nr[0] < CAP:
                        slot = nr[0]; runs[slot, 0] = a_birth; runs[slot, 1] = -1
                    nr[0] += 1
            if not ill and l == 113 and slot >= 0 and runs[slot, 1] < 0:
                runs[slot, 1] = 114
            if ill:
                if slot >= 0 and runs[slot, 1] < 0: runs[slot, 1] = l
                if 100 <= l <= 112 and lt >= 0 and lastv - lt == 4077 and nodd[0] < 4:
                    odd[nodd[0], 0] = t; odd[nodd[0], 1] = lastv; odd[nodd[0], 2] = lt
                    nodd[0] += 1
                lastv = t
        x += DX[d]; y += DY[d]
        if abs(x) > o - 40 or abs(y) > o - 40: acap[1] = 1; return


@njit(parallel=True, cache=True)
def batch(cfgs, Ts, legal, good, G, runs, nr, acap, odd, nodd):
    for ch in prange(NCH):
        g = np.zeros((G, G), np.uint8); lastt = np.full((G, G), -1, np.int64)
        for i in range(ch, cfgs.size, NCH):
            one(cfgs[i], Ts[i], legal, good, G, g, lastt, runs[i], nr[i], acap[i], odd[i], nodd[i])


if __name__ == "__main__":
    legal, good, bad, known = tables()
    T = np.load("trans_n5.npy").astype(np.int64)
    cf = np.random.default_rng(11).choice(T.size, 200000, replace=False).astype(np.int64); M = cf.size
    runs = np.full((M, CAP, 2), -2, np.int32); nr = np.zeros((M, 1), np.int64); acap = np.zeros((M, 2), np.int64)
    odd = np.zeros((M, 4, 3), np.int64); nodd = np.zeros((M, 1), np.int64)
    t0 = time.time(); batch(cf, T[cf], legal, good, 1024, runs, nr, acap, odd, nodd)
    print(f"{M} orbits {time.time()-t0:.0f}s; overflow {int((nr[:,0]>CAP).sum())}; edge {int(acap[:,1].sum())}; max runs {int(nr.max())}")
    np.savez_compressed("explore_drift_200000.npz", cfg=cf, T=T[cf], runs=runs, nr=nr[:, 0], acap=acap[:, 0],
                        odd=odd, nodd=nodd[:, 0])
