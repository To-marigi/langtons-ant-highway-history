"""Exploratory pass for the follow-up of PREREG_frontier (s5 sample, explore_frontier_raw_200000_*.npz). Not a verdict.
Class Z: target runs with no mine on the main path at the rel-22 read (recorder column 3 = 0).
Prints the Z <-> success identity, P(Z | C) by A, and F2-type slopes for Z and C with family-bootstrap intervals,
to set the margins of the follow-up preregistration.
"""
import glob
import numpy as np
from frontier_confirm import groups, fe_slope, Boot, C_IVB, C_TB, C_TEND, C_KHOLE, C_A, C_ENT, C_LEND

fs = sorted(glob.glob("explore_frontier_raw_200000_*.npz"), key=lambda f: int(f.split("_")[-1].split(".")[0]))
fam_all = np.load("family_n5.npy")
rows_l, GZ_l, GC_l = [], [], []
for f in fs:
    c = np.load(f); rows = c["rows"].astype(np.int64)
    srt = np.argsort(c["cfg"]); oi = srt[np.searchsorted(c["cfg"][srt], rows[:, 0])]
    order = np.argsort(oi, kind="stable"); rs = rows[order]; oi_s = oi[order]
    ost = np.searchsorted(oi_s, np.arange(c["cfg"].size)); oc = np.bincount(oi_s, minlength=c["cfg"].size)
    args = (c["niv"].astype(np.int64), c["ivt"].astype(np.int64), c["iva"].astype(np.int64), c["orb"], ost, oc,
            rs[:, C_IVB], rs[:, C_TB], rs[:, C_TEND])
    e = np.zeros(c["cfg"].size, np.int64)
    gz, _ = groups(*args, (rs[:, 4] == 0).astype(np.int64), e)
    gc, _ = groups(*args, (rs[:, C_KHOLE] <= 1).astype(np.int64), e)
    gz[:, 0] = c["cfg"][gz[:, 0]]; gc[:, 0] = c["cfg"][gc[:, 0]]
    rows_l.append(rows); GZ_l.append(gz); GC_l.append(gc)
rows = np.concatenate(rows_l); GZ = np.concatenate(GZ_l); GC = np.concatenate(GC_l)
assert (GZ[:, [0, 1, 2, 4]] == GC[:, [0, 1, 2, 4]]).all()
A = rows[:, C_A]; succ = rows[:, C_LEND] == 114; Z = rows[:, 4] == 0; C = rows[:, C_KHOLE] <= 1
print(f"identity: Z&fail {int((Z & ~succ).sum())}, notZ&succ {int((~Z & succ).sum())} of notZ {int((~Z).sum())}")
BINS = [1000, 1500, 2000, 3000, 6000]
GA = GZ[:, 1].astype(float); gw = GA < 6000; gx = np.log(GA); zg = np.zeros(len(GZ), np.int64)
B = Boot(fam_all[rows[:, 0]], fam_all[GZ[:, 0]], fam_all[GZ[:, 0]], 200, 1)
for nm, y in (("Z", (GZ[:, 3] > 0).astype(float)), ("C", (GC[:, 3] > 0).astype(float)), ("capture-in-interval", GZ[:, 4].astype(float))):
    sh = [round(float(y[(GA >= a) & (GA < b)].mean()), 4) for a, b in zip(BINS[:-1], BINS[1:])]
    print(nm, "share by A_start bin", sh, "slope", B.ci(lambda w, y=y: fe_slope(y, gx, zg, gw, w), "groups"))
W = (A >= 1000) & (A < 6000); x = np.log(np.maximum(A, 1)).astype(float)
print("P(Z|C) slope (entrance FE)", B.ci(lambda w: fe_slope(Z.astype(float), x, rows[:, C_ENT], W & C, w), "runs"))
print("mean mines | C slope (entrance FE)", B.ci(lambda w: fe_slope(rows[:, 4].astype(float), x, rows[:, C_ENT], W & C, w), "runs"))
print("P(Z) by bin, C runs:", [round(float(Z[W & C & (A >= a) & (A < b)].mean()), 4) for a, b in zip(BINS[:-1], BINS[1:])])
