"""Exploratory pass on the §3 sample (seed 11, 200,000 configurations): window vs aligned attempts."""
import time, numpy as np
from align_sim import simulate
T = np.load("trans_n5.npy").astype(np.int64)
cf = np.random.default_rng(11).choice(T.size, 200000, replace=False).astype(np.int64)
t0 = time.time(); wr, ar, info = simulate(cf, T)
print(f"{cf.size} orbits {time.time() - t0:.0f}s; edge {int(info[:, 4].sum())}, overflow {int((info[:, 2] > 0).sum())}")
np.savez_compressed("explore_align_s5.npz", cfg=cf, wr=wr, ar=ar, info=info)
