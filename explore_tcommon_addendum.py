"""Addendum to explore_tcommon.py: integer same-family counts, dT mod 4 excluding equal T, and the t mod 4 <-> position-parity identity."""
import numpy as np
LOG = open("explore_tcommon_addendum.log", "w", encoding="utf-8")
def log(s=""): print(s); LOG.write(s + "\n"); LOG.flush()
T = np.load("release/large/trans_n5.npy").astype(np.int64); F = np.load("family_n5.npy"); N = T.size
cfg = np.arange(N, dtype=np.int64)
log("bit: same-family pairs (count), among them dT%4==0 & dT!=0 / dT!=0 ; P(dT%4==0 | dT!=0) over all pairs")
for i in range(25):
    nb = cfg ^ (1 << i); dT = T[nb] - T; sf = F[nb] == F; nz = dT != 0
    a = int((sf & nz & (dT % 4 == 0)).sum()); b = int((sf & nz).sum())
    log(f" {i:2d}: {int(sf.sum())}, {a}/{b} ; {((dT % 4 == 0) & nz).sum() / nz.sum():.4f}")
# identity check: simulate 200 configs, position parity at time t vs t mod 4
rng = np.random.default_rng(5); bad = 0; tot = 0
for c in rng.choice(N, 200, replace=False):
    g = {}
    for i in range(25):
        if (c >> i) & 1: g[(i % 5 - 2, i // 5 - 2)] = 1
    x = y = d = 0
    for t in range(1, 3001):
        col = g.get((x, y), 0); d = (d + 1) % 4 if col == 0 else (d + 3) % 4; g[(x, y)] = 1 - col
        x += (0, 1, 0, -1)[d]; y += (-1, 0, 1, 0)[d]
        exp = ((-(-t // 2)) % 2, (t // 2) % 2); tot += 1; bad += (x % 2, y % 2) != exp
log(f"identity (x mod 2, y mod 2) == (ceil(t/2) mod 2, floor(t/2) mod 2): violations {bad} / {tot} steps (200 configs x 3000 steps)")
