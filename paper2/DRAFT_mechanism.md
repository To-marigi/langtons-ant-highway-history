# Draft: mechanism sections for paper2 (§4.3–4.5), from FINDINGS_2 §§11–16

Status: draft for review, not merged into `paper.md`. Preregistered results (F§13–15) are stated as findings. Exploratory results (F§11–12, F§16) are labelled as such and are not used as claims. The generative question (why chaos produces long legal runs at a steady rate) stays open, as in §9.

Proposed placement: after §4.2, as §4.3–4.5. Section 4's title stays "What carries the drift of the hazard".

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

### 4.5 What decides a failing run (preregistered, with an exploratory account)
*[F§15–16; preregistration `PREREG_counterfactual.md`; code `cf_confirm.py`, `explore_entrance_geometry*.py`.]*

**Counterfactual flips.** At the start of a run, before its first read, we flipped the colour of one cell and re-ran the same run on the edited board. We used a fresh sample (seed 20261216) and took all 48,685 B runs that reached length 100 and then failed.
- Flipping the cell read at the failing step rescued 0.909 (0.906–0.912) of them to length 114.
- Among rescuing single flips, 0.994 were that cell itself, with the entrance unchanged.
- At most two flips sufficed for 0.979 of the runs.
- Rescued runs stayed legal to length 400 in 99.7 % of cases.
- In 71 % of the rescues, the deciding cell had last been read 13 steps before the run start. In 91 % it was first read inside the run at step 107.

**Exploratory account (§3 sample, not preregistered).** Reconstruct the ant's path from the turn letters alone. The colour of a re-read cell equals the letter of its previous visit. This is an identity of the rule; we used it as a code check on all 7.6 × 10⁶ recorded re-reads.
- Among runs reaching length 100, 87.6 % of B runs but none of 20,020 G runs re-read a cell between steps 100 and 113 whose previous visit precedes the word. (Visits more than 60 steps earlier are not counted.)
- For the dominant bad entrance (81 % of B runs reaching length 100), the path returns at step 107 to the cell visited 13 steps before the run start. When that earlier letter is L, the run fails at step 107 by construction (6,227 runs). The empirical content is the return itself and the fact that all 407 runs with R reached length 114.
- For two other bad entrances, the re-read at step 107 is of the cell visited 9 steps before the run start. That letter opens the illegal window just before the run, and it is forced to be L. Those entrances fail whenever the path returns there; none of their runs reaching length 100 succeeded. For the remaining six bad entrances (1,299 runs reaching 100), this account explains between 22 % and 99 % of failures, depending on the entrance.
- On this account, an entrance is bad because its legal continuation returns, after step 100, to a cell whose colour the entrance does not fix.

**What this does not show.** The flips are edits of the board, not something the dynamics does. How often the dynamics supplies the right colour is a separate question. The exploratory account has not been tested on a fresh sample. We also tried an operational "inventory", the number of greedy repairs a failing G run needs (F§16). Greedy repair often fails where an exact two-flip repair exists, so this quantity is not usable, and we do not report it.

---

## Notes for the merge (not paper text)
- §4.2's closing paragraph ("A falling attempt rate could come from selection … or from a homogeneous change"): §4.4 answers it only for the proxy (early failure of G runs far from capture). Keep the paragraph and add a forward pointer that says exactly that.
- Abstract and introduction: add one sentence on §4.3–4.5. Keep "new contributions" as §§4.2–8 plus integration, now including §4.3–4.5.
- §9 "Toward a proof": add that the decisive failures are single-cell and geometric (§4.5), so the open lemma concerns the frequency of good entrances, not the success of long runs.
- Reproducibility (§10): add `PREREG_fate.md`, `PREREG_drift.md`, `PREREG_counterfactual.md` and their seeds 20261214, 20261215, 20261216, plus the code checks `fate_confirm_check*.json`, `drift_confirm_check.json` and `cf_confirm_check.json`.
- The §13 Δ = 4,077 bin was a code error, corrected in F§13. The paper does not report that bin.
