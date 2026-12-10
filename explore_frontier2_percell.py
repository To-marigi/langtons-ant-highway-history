"""Post-hoc (not preregistered): per-new-cell rates in the PREREG_frontier2 run records. Intervals that contain the
capture birth are excluded, because their length includes the highway cells up to T + 700."""
import glob
import numpy as np
fs = sorted(glob.glob("frontier2_confirm_raw_run_*.npz"), key=lambda f: int(f.split("_")[-1][:-4]))
G = np.concatenate([np.load(f)["groups"] for f in fs])   # cfg, A_start, N_G, n_C, cap_in, dA, n_Z
L = open("explore_frontier2_percell.log", "w", encoding="utf-8")
for a, b in ((1000, 1500), (1500, 2000), (2000, 3000), (3000, 6000), (6000, 10 ** 9)):
    s = (G[:, 1] >= a) & (G[:, 1] < b); n = s & (G[:, 4] == 0)
    dA = G[n, 5].sum()
    t = (f"[{a},{b}): intervals {s.sum()} (non-capture {n.sum()})  per interval: N_G {G[n, 2].mean():.4f} hasZ {(G[n, 6] > 0).mean():.4f} "
         f"hasC {(G[n, 3] > 0).mean():.4f} mean dA {G[n, 5].mean():.2f} | per 1000 new cells: target runs {1000 * G[n, 2].sum() / dA:.3f} "
         f"Z runs {1000 * G[n, 6].sum() / dA:.3f} C runs {1000 * G[n, 3].sum() / dA:.3f} intervals {1000 * n.sum() / dA:.2f}")
    print(t); L.write(t + "\n")
