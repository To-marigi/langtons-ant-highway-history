"""Exploratory analysis of seed_census_200000.npz (FINDINGS_2 s12). agh outcome 1 also contains the 462
runs that failed after length 114 (window capped at 122 steps). Lengths use the s11 convention:
the census events l == 21 / l == 113 are runs reaching length 22 / 114."""
import json, collections as C
import numpy as np

d = np.load("seed_census_200000.npz"); E = d["edges"]; codes = d["codes"]
ent = json.load(open("entrance_words.json", encoding="utf-8"))
enc = lambda s: int("".join('1' if ch == 'R' else '0' for ch in s), 2)
dec = {i: next(r for r in ent if enc(r["entrance"]) == int(c)) for i, c in enumerate(codes)}
good = [i for i, r in dec.items() if r["p_success"] >= 0.9 and r["success"] + r["fail_l_ge_100"] >= 100]
bad = [i for i, r in dec.items() if r["p_success"] <= 0.1 and r["success"] + r["fail_l_ge_100"] >= 50]
B = d["births"]; expo = d["expo"]; NE = B.shape[1]
rec = d["rec"].reshape(-1, d["rec"].shape[-1]); rec = rec[rec[:, 0] != -2]
succ = rec[rec[:, 6] < 0]; fail = rec[(rec[:, 6] >= 100) & (rec[:, 6] <= 112)]   # failures after 114 (462) also have a record
out = {}

# 1. validation against run_fate (s11)
rf = np.load("run_fate_200000.npz"); N = rf["cnt"].sum(1)
fl = [json.loads(l) for l in open("run_fate_200000_failed.jsonl", encoding="utf-8")]
fj = C.Counter(r["word"][:30] for r in fl if 100 <= r["l"] <= 112)
fc = C.Counter(dec[int(e)]["entrance"] for e in fail[:, 8])
out["validation"] = dict(births_total=int(B.sum()), runs_reaching_22_s11=int(N[22]),
                         runs_reaching_114=int(len(succ)), N114_s11=int(N[114]),
                         fail_100_112_by_entrance_equal=(fj == fc), n_fail=int(len(fail)))
print("validation", out["validation"])

# 2. frontier
f30 = d["f30"]; fb = d["fsteps"] / np.maximum(d["steps"], 1)
print("A-bin | fresh frac: word first 30 | 30 steps before s0 | all chaos steps")
out["frontier"] = []
for b in range(len(expo)):
    if not expo[b]: continue
    r = dict(bin=[int(E[b]), int(E[b + 1])], in_word=f30[b, 0] / f30[b, 1], before=f30[b, 2] / max(f30[b, 3], 1),
             baseline=float(fb[b]))
    out["frontier"].append(r); print(r["bin"], f"{r['in_word']:.4f} {r['before']:.4f} {r['baseline']:.4f}")

# 3. rates and entrance-matched survival from length 22 to 114
def binof(a): return int(np.searchsorted(E, a, side="right") - 1)
S = np.zeros((len(expo), NE))
for e, a in zip(succ[:, 8], succ[:, 5]): S[binof(a), int(e)] += 1
print("A-bin | per 1000 new cells: births22 good, bad, unlisted | reached114 total | P(114|22) good +- se, bad")
out["rates"] = []
for b in range(len(expo)):
    if not expo[b]: continue
    k = expo[b] / 1000; ng = B[b, good].sum(); sg = S[b, good].sum(); nb_ = B[b, bad].sum(); sb = S[b, bad].sum()
    pg = sg / ng; se = np.sqrt(pg * (1 - pg) / ng)
    r = dict(bin=[int(E[b]), int(E[b + 1])], expo=int(expo[b]), births22_all=B[b].sum() / k, births22_good=ng / k,
             births22_bad=nb_ / k, births22_unlisted=B[b, NE - 1] / k, reached114=S[b].sum() / k,
             p_good=pg, p_good_se=se, n_good=int(ng), p_bad=sb / max(nb_, 1), n_bad=int(nb_))
    out["rates"].append(r)
    print(r["bin"], f"{r['births22_good']:.3f} {r['births22_bad']:.3f} {r['births22_unlisted']:.2f} | "
          f"{r['reached114']:.3f} | {pg:.4f}+-{se:.4f} (n {ng}) {r['p_bad']:.4f} (n {nb_})")

# 4. seeds = (word, visited mask) classes
hs = C.Counter(succ[:, 0].tolist())
per = []
for i in good + bad:
    x = succ[succ[:, 8] == i]
    if len(x):
        c = C.Counter(x[:, 0].tolist())
        per.append(dict(entrance=dec[i]["entrance"], n=len(x), masks=len(c), top_mask_share=c.most_common(1)[0][1] / len(x)))
out["seeds"] = dict(reached114=len(succ), distinct=len(hs), per_entrance=per)
print("reached114 distinct (word, mask) classes:", len(hs))
for p in per: print("  ", p)

# 5. ages of old cells read in the window (reached 114), by k<10 / k>=10 and colour
agh = d["agh"]  # [outcome, entrance, kband, colour(0 white,1 black), agebin]
lab = ["1", "2-3", "4-7", "8-15", "16-31", "32-63", "64-127", "128-255", "256-511", "512-1023", ">=1024"]
def prof(h):
    n = h.sum(); bins = list(h[:10]) + [h[10:-1].sum()]
    return dict(n=int(n), init_black=float(h[-1] / n), share=[round(float(v / n), 3) for v in bins],
                lt8=float(h[:3].sum() / n), lt16=float(h[:4].sum() / n))
out["ages"] = {}
for oc, on in ((0, "reached114"), (1, "failed100_112")):
    for kb, kn in ((0, "k<10"), (1, "k>=10")):
        for col, cn in ((0, "white"), (1, "black")):
            p = prof(agh[oc, :, kb, col].sum(0)); out["ages"][f"{on} {kn} {cn}"] = p
            print(on, kn, cn, "n", p["n"], "age<8", round(p["lt8"], 3), "age<16", round(p["lt16"], 3), "init-black", round(p["init_black"], 3))
print("age bins:", lab)
for kk, p in out["ages"].items(): print(" ", kk, p["share"])
# per record: any recent (age <= 9) old cell at k >= 10?
out["recent_k_ge_10"] = dict(reached114=float(np.mean(succ[:, 9] > 0)), failed=float(np.mean(fail[:, 9] > 0)))
print("share of records with an old cell of age<=9 read at k>=10:", out["recent_k_ge_10"])
top = [h for h, _ in hs.most_common(8)]
out["top_seeds"] = []
for h in top:
    x = succ[succ[:, 0] == h]; e = int(C.Counter(x[:, 8].tolist()).most_common(1)[0][0])
    t = dict(n=len(x), entrance=dec[e]["entrance"] if e < len(dec) else "other", n_fresh=int(x[0, 1]),
             n_old=int(x[0, 2]), n_old_black=int(x[0, 3]), min_age_all_med=float(np.median(x[:, 4])),
             min_age_k_ge_10_med=float(np.median(x[:, 10])), recent_k_ge_10=float(np.mean(x[:, 9] > 0)))
    out["top_seeds"].append(t); print("  seed", t)
json.dump(out, open("seed_analysis.json", "w", encoding="utf-8"), indent=1, default=float)
