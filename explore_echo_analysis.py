"""Analysis of explore_echo_*.npz (exploratory, s5 sample). Code checks first, then the PREREG_echo.md indicators.
Usage: python explore_echo_analysis.py file1.npz [file2.npz ...]"""
import sys
import numpy as np

K = 60


def load(files):
    R, V = [], []  # per run rows, per flip rows
    for f in files:
        z = np.load(f); runs = z["runs"]; tg = z["tg"]; ntg = np.minimum(z["ntg"], tg.shape[1]); rec = z["rec"]
        cfg = z["cfg"]
        for i in range(cfg.size):
            for k in range(ntg[i]):
                r = runs[i, tg[i, k]]
                R.append((cfg[i], r[0], r[1], r[2], r[3], r[5], r[6], r[7]))
                for D in range(K + 1):
                    v = rec[i, k, D]
                    V.append((len(R) - 1, *v))
    R = np.array(R, np.int64); V = np.array(V, np.int64)
    return R, V


def main(files):
    R, V = load(files)
    # R: cfg, t0, cls, A_birth, end, tau_base, end_replay, l400_replay
    # V: run, delta, right, fwd, s_r, end, tau, l400, steps, edge, valid
    print(f"target runs {len(R)}; G {int((R[:,2]==0).sum())} B {int((R[:,2]==1).sum())}")
    print("== code checks ==")
    print("replay end == pass-0 end mismatches:", int((R[:, 4] != R[:, 6]).sum()))
    succ = R[:, 4] == 114
    print("successful runs with tau_base != 0:", int((R[succ, 5] != 0).sum()))
    print("failed runs with tau_base == 0:", int((R[~succ, 5] == 0).sum()), "; censored/edge baseline:", int((R[:, 5] < 0).sum()))
    v = V[V[:, 10] == 1]
    base_end = R[v[:, 0], 4]; base_tau = R[v[:, 0], 5]
    nore = v[:, 4] < 0
    print("flips with no re-read and tau != tau_base:", int((v[nore, 6] != base_tau[nore]).sum()), "of", int(nore.sum()))
    late = (v[:, 4] > base_end + 1) | nore
    print("flips re-read after the run end with end != base end:", int((v[late, 5] != base_end[late]).sum()), "of", int(late.sum()))
    print("flip censored", int((v[:, 6] == -1).sum()), "edge", int((v[:, 6] == -2).sum()), "max steps", int(v[:, 8].max()))
    # layers
    sr = v[:, 4]; endb = np.where(base_end == 114, 113, base_end)  # last read of the run is step end+1 (114 for success)
    layer = np.full(len(v), 3)  # N
    layer[(sr >= 1) & (sr <= 21)] = 0  # E
    layer[(sr >= 22) & (sr <= endb + 1)] = 1  # R
    layer[sr > endb + 1] = 2  # P
    cls = R[v[:, 0], 2]
    print("== indicators ==")
    for nm, m in (("G success", (cls == 0) & (base_end == 114)), ("B fail 100-112", (cls == 1) & (base_end >= 100) & (base_end <= 112))):
        vm = v[m]; lm = layer[m]
        print(f"-- {nm}: runs {len(np.unique(vm[:,0]))}, flips {len(vm)}; layer E/R/P/N",
              [int((lm == j).sum()) for j in range(4)])
        for j, ln in ((0, "E"), (1, "R")):
            w = vm[lm == j]
            if len(w) == 0: continue
            tau = w[:, 6]; ok = tau >= 0
            tb = R[w[:, 0], 5]
            dl = tau[ok] - tb[ok]
            print(f"   {ln}: tau==0 {np.mean(tau==0):.3f}; tau median {np.median(tau[ok]):.0f} p90 {np.percentile(tau[ok],90):.0f}; "
                  f"delta<0 {np.mean(dl<0):.3f} =0 {np.mean(dl==0):.3f} >0 {np.mean(dl>0):.3f}; censored {np.mean(~ok):.4f}")
            if nm == "G success" and j == 1:
                broke = w[:, 5] < 114
                print(f"   R not broken (end 114): {int((~broke).sum())}")
                rb = w[broke & ok]
                brk = rb[:, 6] - rb[:, 5]  # failing read at time t0 + end; t_cap - (t0 + end)
                print(f"   recovery (tau - end) median {np.median(brk):.0f}, p10 {np.percentile(brk,10):.0f}, p90 {np.percentile(brk,90):.0f}; "
                      f"share < 200: {np.mean(brk<200):.3f}")
        # per delta
        if nm == "B fail 100-112":
            rr = vm[(lm == 1) & (vm[:, 6] == 0)]
            u, c = np.unique(rr[:, 1], return_counts=True)
            print("   tau==0 cells by delta:", dict(zip(u.tolist(), c.tolist())))
    # baseline: natural failures of runs reaching 100 (any entrance) -> start of the next run reaching 114
    nat = []
    for f in files:
        z = np.load(f); runs = z["runs"]; nr = np.minimum(z["nr"], runs.shape[1])
        for i in range(runs.shape[0]):
            rr = runs[i, :nr[i]]
            for a in range(nr[i]):
                if 100 <= rr[a, 3] < 114:
                    nxt = [rr[b, 0] for b in range(a + 1, nr[i]) if rr[b, 3] == 114]
                    if nxt: nat.append((rr[a, 2], nxt[0] - (rr[a, 0] + rr[a, 3])))
    nat = np.array(nat)
    gs = (cls == 0) & (base_end == 114) & (layer == 1) & (v[:, 5] < 114) & (v[:, 6] >= 0)
    w = v[gs]; brk = w[:, 6] - w[:, 5]; ab = R[w[:, 0], 3]
    print("== recovery vs natural failure (time from the failing read to the start of the next 114 run), by A_birth ==")
    for lo, hi in ((0, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 10**9)):
        m1 = (ab >= lo) & (ab < hi); m2 = (nat[:, 0] >= lo) & (nat[:, 0] < hi) if len(nat) else np.zeros(0, bool)
        s1 = f"broken G n={int(m1.sum())} med {np.median(brk[m1]):.0f}" if m1.any() else "broken G n=0"
        s2 = f"natural n={int(m2.sum())} med {np.median(nat[m2,1]):.0f}" if m2.any() else "natural n=0"
        print(f"   A_birth [{lo},{hi}): {s1}; {s2}")
    return R, V


if __name__ == "__main__":
    main(sys.argv[1:])
