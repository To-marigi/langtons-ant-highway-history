"""Runs that reached length 100 (s5, exploratory): reads at steps 22..113 of cells whose previous visit lies before the
word start (rel < -8, within 60 steps), per entrance; success by the letter of that previous visit."""
import numpy as np
from collections import Counter, defaultdict
from explore_entrance_geometry_analysis import path, prev_visits, PRE   # (importing re-runs that module's report)

def run(fn, cls, label):
    z = np.load(fn); R = z["runs"]; L = z["lets"]
    sel = np.nonzero((R[:, 0] == cls) & (R[:, 1] >= 99))[0]          # reached length 100 (l_end >= 99 means 100 windows? see note)
    sel = sel[R[sel, 1] >= 100]
    print(f"\n===== {label}: runs reaching 100: {len(sel)}, success {(R[sel, 1] == 114).mean():.4f}")
    by = defaultdict(list)
    for r in sel:
        lend = R[r, 1]; n = PRE + lend + 2 if lend < 114 else PRE + 115
        le = L[r, :n]; P = path(le, n); pv = prev_visits(P); relv = np.arange(n) - PRE
        ex = [(int(relv[i]), int(relv[pv[i]]), int(le[pv[i]])) for i in range(PRE + 22, n) if pv[i] >= 0 and relv[pv[i]] < -8]
        e = (int(R[r, 3]) << 15) | int(R[r, 4])
        by[e].append((lend, ex, int(R[r, 2])))
    for e, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        if len(rs) < 30: continue
        succ = np.array([x[0] == 114 for x in rs])
        nex = np.array([len(x[1]) for x in rs])
        c = Counter((x[1][0][0], x[1][0][1]) for x in rs if x[1])
        print(f"  {np.binary_repr(e, 30).replace('1','R').replace('0','L')}: runs {len(rs)}, success {succ.mean():.3f}; "
              f"runs with an exposed read at steps 22-113: {(nex > 0).mean():.3f}; first exposed (step, rel') top {c.most_common(3)}")
        # success by the letter of the previous visit of the dominant exposed read
        if c:
            (s0, p0), _ = c.most_common(1)[0]
            for v in (0, 1):
                m = np.array([any(a == s0 and b == p0 and lv == v for a, b, lv in x[1]) for x in rs])
                if m.sum(): print(f"      exposed read at step {s0} from rel {p0}, previous letter {'R' if v else 'L'}: runs {m.sum()}, success {succ[m].mean():.3f}")
            m = np.array([not any(a == s0 and b == p0 for a, b, lv in x[1]) for x in rs])
            if m.sum(): print(f"      without that read: runs {m.sum()}, success {succ[m].mean():.3f}")
        # among failed runs, failing read is exposed?
        fl = ~succ
        fe = np.array([any(a == x[0] + 1 for a, b, lv in x[1]) for x in rs])
        if fl.any(): print(f"      failed {fl.sum()}: failing read is an exposed read {fe[fl].mean():.3f}; failing D top {Counter(x[2] for x in rs if x[0] < 114).most_common(3)}")

run("explore_geom_B.npz", 1, "B")
run("explore_geom_G.npz", 0, "G (first 20,000 orbits)")
