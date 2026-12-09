"""Exploratory (not preregistered), s5 sample: an operational 'inventory' for good-entrance runs.
For every G run reaching length 22 (t0 <= T + 50) that fails, greedy repair at the run start: up to KMAX flips, each
time adding the flip (among cells read by the current counterfactual run) that makes the run longest; k = number of
flips when length 114 is reached (99 = not within KMAX). Successful runs have k = 0. Recorded with A_birth and A_cap.
"""
import sys, time
import numpy as np
from numba import njit, prange
from fate_confirm import tables, member
from explore_counterfactual import cf_sim, distinct

CAPR = 48; NCH = 256; KMAX = 6


@njit(cache=True)
def one(cfg, T, legal, good, G, g, lastt, runs, nr, acap, rx, ry, rx2, ry2, ux, uy, cx2, cy2, first2, fx, fy):
    o = G // 2
    DX = (0, 1, 0, -1); DY = (-1, 0, 1, 0)
    mask = np.uint64((1 << 30) - 1)
    for ps in range(2):
        g[:, :] = 0; lastt[:, :] = -1
        for i in range(25):
            if (cfg >> i) & 1: g[o + i // 5 - 2, o + i % 5 - 2] = 1
        x = 0; y = 0; d = 0; cd = 0; h = np.uint64(0); lastv = 8; area = 0; a_birth = 0; slot = -1; k = 0
        for t in range(T + 300):
            if t == lastv + 1:
                a_birth = area; slot = -1
            if ps == 1:
                while k < min(nr[0], CAPR) and runs[k, 0] < t: k += 1
                if k < min(nr[0], CAPR) and runs[k, 0] == t and runs[k, 2] < 114:
                    lend, n = cf_sim(g, o, x, y, d, cd, lastv, t, legal, rx2, ry2, ux, uy)
                    runs[k, 4] = lend
                    nk = 0; found = 0; nn = n
                    while nk < KMAX and found == 0:
                        mm = distinct(rx2, ry2, nn, cx2, cy2, first2)
                        best = -1; bj = -1
                        for j in range(mm):
                            skip = False
                            for u in range(nk):
                                if fx[u] == cx2[j] and fy[u] == cy2[j]: skip = True
                            if skip: continue
                            g[o + cy2[j], o + cx2[j]] = 1 - g[o + cy2[j], o + cx2[j]]
                            lf, nf = cf_sim(g, o, x, y, d, cd, lastv, t, legal, rx, ry, ux, uy)
                            g[o + cy2[j], o + cx2[j]] = 1 - g[o + cy2[j], o + cx2[j]]
                            if lf > best: best = lf; bj = j
                            if lf == 114: break
                        if bj < 0: break
                        fx[nk] = cx2[bj]; fy[nk] = cy2[bj]; nk += 1
                        g[o + fy[nk - 1], o + fx[nk - 1]] = 1 - g[o + fy[nk - 1], o + fx[nk - 1]]
                        if best == 114: found = 1
                        else: cur, nn = cf_sim(g, o, x, y, d, cd, lastv, t, legal, rx2, ry2, ux, uy)
                    for u in range(nk - 1, -1, -1):
                        g[o + fy[u], o + fx[u]] = 1 - g[o + fy[u], o + fx[u]]
                    runs[k, 3] = nk if found == 1 else 99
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
                if ps == 0:
                    if not ill and l == 21 and lastv + 1 <= T + 50:
                        code = np.int64((h >> np.uint64(1)) & mask)
                        if member(code, good):
                            if nr[0] < CAPR:
                                slot = nr[0]; runs[slot, 0] = lastv + 1; runs[slot, 1] = a_birth; runs[slot, 2] = -1
                                runs[slot, 3] = 0
                            nr[0] += 1
                    if not ill and l == 113 and slot >= 0 and runs[slot, 2] < 0: runs[slot, 2] = 114
                    if ill and slot >= 0 and runs[slot, 2] < 0: runs[slot, 2] = l
                if ill: lastv = t
            x += DX[d]; y += DY[d]
            if abs(x) > o - 40 or abs(y) > o - 40: acap[1] = 1; return


@njit(parallel=True, cache=True)
def batch(cfgs, Ts, legal, good, G, runs, nr, acap):
    for ch in prange(NCH):
        g = np.zeros((G, G), np.uint8); lastt = np.full((G, G), -1, np.int64)
        rx = np.zeros(512, np.int64); ry = np.zeros(512, np.int64); rx2 = np.zeros(512, np.int64); ry2 = np.zeros(512, np.int64)
        ux = np.zeros(512, np.int64); uy = np.zeros(512, np.int64)
        cx2 = np.zeros(256, np.int64); cy2 = np.zeros(256, np.int64); first2 = np.zeros(256, np.int64)
        fx = np.zeros(KMAX, np.int64); fy = np.zeros(KMAX, np.int64)
        for i in range(ch, cfgs.size, NCH):
            one(cfgs[i], Ts[i], legal, good, G, g, lastt, runs[i], nr[i], acap[i], rx, ry, rx2, ry2, ux, uy, cx2, cy2, first2, fx, fy)


if __name__ == "__main__":
    N = int(sys.argv[1])
    legal, good, bad, known = tables()
    T = np.load("trans_n5.npy").astype(np.int64)
    cf = np.random.default_rng(11).choice(T.size, 200000, replace=False).astype(np.int64)[:N]
    runs = np.full((N, CAPR, 5), -2, np.int32); nr = np.zeros((N, 1), np.int64); acap = np.zeros((N, 2), np.int64)
    t0 = time.time(); batch(cf, T[cf], legal, good, 1024, runs, nr, acap)
    print(f"{N} orbits {time.time() - t0:.0f}s; edge {int(acap[:, 1].sum())}, overflow {int((nr[:, 0] > CAPR).sum())}")
    np.savez_compressed(f"explore_inventory_{N}.npz", cfg=cf, runs=runs, nr=nr[:, 0], acap=acap[:, 0])
