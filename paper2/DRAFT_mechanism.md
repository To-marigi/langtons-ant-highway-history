# Draft: mechanism sections for paper2 (§4.3–4.6), from FINDINGS_2 §§11–19

Status: §4.3–4.5 were merged into `paper.md` on 2026-12-09; §4.6 (the echo measurement) was merged on 2026-12-10 as the closing block of `paper.md` §4.5, not as a separate section. Kept for the record. Preregistered results (F§13–15, F§17, F§19) are stated as findings. Exploratory results (F§11–12, F§16) are labelled as such and are not used as claims. The generative question (why chaos produces long legal runs at a steady rate) stays open, as in §9.

Proposed placement: after §4.2, as §4.3–4.6. Section 4's title stays "What carries the drift of the hazard".

---

### 4.3 Where the frequency drift sits: survival from length 22 (preregistered)
*[F§11–13; preregistration `PREREG_fate.md`; code `fate_confirm.py`.]*

§4.2 located the drift in the frequency of long legal runs. Here we ask at which stage of a run's life the frequency falls.

**Entrances.** We call the first 30 turn letters of a run's word its *entrance*. The word starts 8 steps before the first legal window. An exploratory pass on the §3 sample (F§11–12) found that the success of runs reaching length 100 is almost determined by the entrance. Per entrance, the success probability is either ≥ 0.958 or ≤ 0.061. From that pass we froze two lists: 15 good entrances (G) and 9 bad entrances (B). We then tested them on a fresh sample of 10⁶ configurations (seed 20261214), excluding the families of all earlier samples.

**Results.**
- Runs reaching length 100 with a G entrance succeeded with probability 0.9956 (0.9955–0.9957). With a B entrance the probability was 0.050 (0.048–0.052). Every individual entrance with at least 100 runs met its threshold.
- Outside the 54 entrances seen in the exploratory pass lie 0.0028 % of runs reaching length 100.
- For G entrances, write the rate of runs reaching length 114 per explored cell as r = n · P. Here n is the birth rate of runs reaching length 22 and P is the survival probability from 22 to 114. On log A the slopes are:
  - b_r = −0.112 (−0.126 to −0.098);
  - b_n = +0.020 (+0.012 to +0.029);
  - b_P = −0.132.
  The survival share is S_P = 1.18 (1.10 to 1.28). The drift is carried entirely by survival from 22 to 114, and births rise slightly.
- Robustness: shifting the word start by −4, −13 and −18 steps leaves the bimodality intact. At most 0.56 % of runs belong to entrances with intermediate success.

### 4.4 Early failure far from capture rises within an orbit (preregistered)
*[F§14; preregistration `PREREG_drift.md`; code `drift_confirm.py`.]*

A falling survival probability could come from two sources. One is selection: orbits differ, and late-captured orbits dominate large A. The other is a within-orbit change. Comparing runs before and after within an orbit is biased, because reaching length 114 almost always means capture. We therefore measured early failure, 1[failure before length 30]. It carries about two thirds of the survival drift. We measured it only for G runs whose birth lies at least 1,000 explored cells before capture, on a fresh sample (seed 20261215).
- Pooled slope on log A: 0.078 (0.069–0.087).
- Within-orbit slope: 0.079 (0.066–0.093).
- Ratio ρ = 1.02 (0.89–1.15). For this proxy the verdict is within-orbit change ("environment"). It does not cover the remaining third of the survival drift (lengths 30–114) or runs near capture.
- The ratio stayed between 0.88 and 1.03 under the reported variations of the capture margin and the threshold.
- Comparing cohorts at fixed A shows no consistent selection gradient.
- What this cannot separate: A and elapsed time. "Within-orbit" means something that changes along an orbit, not necessarily the amount of debris.

### 4.5 What decides a failing run (preregistered)
*[F§15–17; preregistrations `PREREG_counterfactual.md`, `PREREG_geometry.md`; code `cf_confirm.py`, `geom_confirm.py`.]*

**Counterfactual flips.** At the start of a run, before its first read, we flipped the colour of one cell and re-ran the same run on the edited board. We used a fresh sample (seed 20261216) and took all 48,685 B runs that reached length 100 and then failed.
- Flipping the cell read at the failing step rescued 0.909 (0.906–0.912) of them to length 114.
- Among rescuing single flips, 0.994 were that cell itself, with the entrance unchanged.
- At most two flips sufficed for 0.979 of the runs.
- Rescued runs stayed legal to length 400 in 99.7 % of cases.
- In 71 % of the rescues, the deciding cell had last been read 13 steps before the run start. In 91 % it was first read inside the run at step 107.

**Geometry of the deciding read (preregistered).** An exploratory pass on the §3 sample (F§16) was confirmed on a fresh sample of 10⁶ configurations (seed 20261217), excluding the families of all earlier samples (F§17). We reconstruct the ant's path from the turn letters alone. The colour of a re-read cell equals the letter of its previous visit; this is an identity of the rule, and we used it as a code check on 1.6 × 10⁷ recorded re-reads.
- A *late re-read* is a read at steps 100–113 of a cell whose previous visit lies 9–60 steps before the run start, that is, on the ant's track just before the word. Among runs reaching length 100, late re-reads occur in 0.875 (0.872–0.878) of B runs and in 8 of 100,095 G runs.
- For the dominant bad entrance (81 % of B runs reaching length 100), the path returns at step 107 to the cell visited 13 steps before the run start, in 0.819 (0.815–0.822) of runs that reach that step. When the earlier letter there is L, the run fails at step 107 by construction (31,730 runs). The empirical content is the return itself and the fact that all 2,178 runs with R reached length 114 (lower bound 0.998).
- The entrance's success probability, 0.062, is therefore set mainly by how often that one letter is R among returning runs (0.064). The share of R falls along the run: 0.268 at length 22, 0.111 at step 107, 0.064 among returners.
- Two other bad entrances return at step 107 to the cell visited 9 steps before the run start. That letter opens the illegal window just before the run, so it is forced to be L, and those entrances fail whenever the path returns there. For the remaining six bad entrances, late re-reads occur in 0.33–1.00 of runs, depending on the entrance. For four of them, most failures are not explained this way. This was reported, not judged.

On this account, an entrance is bad because its legal continuation returns, after step 100, to a cell on the ant's recent track whose colour the entrance does not fix.

**What this does not show.** The flips are edits of the board, not something the dynamics does. How often the dynamics supplies the right colour is a separate question; we report the share of R but not its cause. Cells visited more than 60 steps earlier, and fresh cells, are outside the geometric account. We also tried an operational "inventory", the number of greedy repairs a failing G run needs (F§16). Greedy repair often fails where an exact two-flip repair exists, so this quantity is not usable, and we do not report it.

### 4.6 A good entrance is a narrow gate (preregistered)
*[F§19; preregistration `PREREG_echo.md` (two stages, both committed before the measurement); code `echo_confirm.py`.]*

§4.5 used a run-level outcome: does this run reach length 114? For a successful run that outcome carries no information. Changing any colour the run reads changes its word, and the run stops being legal. Here we use an orbit-level outcome instead: the time until a run reaching length 114 starts.

At the start of a run, before its first read, we flipped one cell chosen by its age Δ. This is the cell read Δ steps before the illegal window that precedes the run (Δ = 0–60) and not read again since. We then followed the orbit for up to 10⁶ steps. We used a fresh sample of 10⁶ configurations (seed 20261218), excluding the families of all earlier samples: 999,043 successful G runs and 49,033 B runs that reached length 100 and then failed.

- **Breaking a good run sends the orbit back to chaos.** Consider the flips that broke a successful G run, that is, flips of a cell re-read at step 22 or later. In only 0.2418 (0.2415–0.2421) of them did a run reaching length 114 start within 200 steps of the failing read. The median recovery time was 1,828 steps (quartiles 258 and 5,692), the same order as a whole transient of a 5×5 configuration (mean 4,251 steps).
- The old cells whose flip rescues a failed B run lie at Δ = 9, 13 or 17 in 0.942 (0.940–0.945) of rescues. This re-confirms §4.5 within Δ ≤ 60.
- Successful G runs almost never re-read the cells of Δ = 9–13 at step 22 or later: 0.0027 (0.0026–0.0028). These are the cells that decide B runs (§4.5).

So a good entrance is not a basin that absorbs nearby perturbations. It is a narrow gate. One changed colour on the path of a run about to be captured typically costs a fresh period of chaos.

**What this does not show.** The flips are edits of the board, not something the dynamics does. Length 114 is close to capture but not the same, and the edited boards are not covered by the exhaustive 5×5 check. Counts are per flip, and several flips come from one run, so the intervals are family bootstraps. Recovery after a natural failure of a run reaching length 100 is 5–10 times faster at matched A. We report this but do not interpret it, because natural failures are mostly B runs and the two groups differ in composition.

---

## Notes for the merge (not paper text)
- §4.2's closing paragraph ("A falling attempt rate could come from selection … or from a homogeneous change"): §4.4 answers it only for the proxy (early failure of G runs far from capture). Keep the paragraph and add a forward pointer that says exactly that.
- Abstract and introduction: add one sentence on §4.3–4.6. Keep "new contributions" as §§4.2–8 plus integration, now including §4.3–4.6.
- §9 "Toward a proof": add that the decisive failures are single-cell and geometric (§4.5), so the open lemma concerns the frequency of good entrances, not the success of long runs. Add from §4.6 that reaching a good entrance cannot be treated as capture: one flipped cell on the run's path sends the orbit back to chaos in about three quarters of cases, so the lemma must concern passing the gate, not only reaching it.
- Reproducibility (§10): add `PREREG_fate.md`, `PREREG_drift.md`, `PREREG_counterfactual.md`, `PREREG_geometry.md` and their seeds 20261214, 20261215, 20261216, 20261217, plus the code checks `fate_confirm_check*.json`, `drift_confirm_check.json`, `cf_confirm_check.json` and `geom_confirm_check.json`. Note the §17 deviation (2 G orbits at the record cap; verdict unchanged at cap 400). Add `PREREG_echo.md` (Stage 1 af2991d, Stage 2 212f85f), seed 20261218, and the code checks `echo_confirm_check5.json` (exploratory values reproduced exactly) and `echo_confirm_check15.json` (0 mismatches against the §15 flip record on 8,434 runs). Note the §19 deviation (1 orbit over the cap of 4 target runs; verdict unchanged at cap 16).
- The §13 Δ = 4,077 bin was a code error, corrected in F§13. The paper does not report that bin.
