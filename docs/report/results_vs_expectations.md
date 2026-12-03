# Results vs expectations (task 4.10)

This document compares the 9 new runs (CIFAR-10, CIFAR-100 and SVHN, seeds 42–44) with the expectations committed before any of them was analysed (`docs/report/expectations.md`, commit 2723cd5). The expectations are not edited; where we were wrong, this document says so.

*Phase 5 (FashionMNIST and GTSRB) is compared with its own expectations in `results_vs_expectations_phase5.md`.*

- **Numbers:** `python experiments/analysis/run_pipeline.py`, then `python experiments/analysis/check_expectations.py` (output saved in `experiments/analysis/output/check_expectations.txt`).
- **Units:** AURC values are exact test AURC × 1000, the mean over 3 seeds unless stated otherwise.
- **Verdict criteria** (fixed in advance):
  - a start is in range if it is for all 3 seeds;
  - A is better (worse) than B if its AURC is lower (higher) in every seed; otherwise it's a tie.
- **Scope:** every statement below is about these runs: ResNet-18, 100 epochs, a learning rate halved after epochs 25, 50 and 75, 3 seeds. None is a claim about diverse selection or SPTD in general.

## Summary

Counted from the verdicts in sections 1–5:

| | Confirmed | Partly | Refuted | Not a real test |
|---|---|---|---|---|
| Main hypotheses (H1–H5) | 1 (H2) | 4 (H1, H3, H4, H5) | 0 | half of H1 |
| Accuracy and training curves (section 1) | 7 | 0 | 2 | — |
| Where each rule starts (section 3) | 15 | 7 | 0 | — |
| How well each rule does (section 4) | 9 | 5 | 3 | — |
| Study as a whole (S1–S6) | 2 | 2 | 1 | 1 (S4) |
| Reference rows (section 5) | 2 | 0 | 0 | — |

What we got right, and what we got wrong:
1. **Right: the learning-rate schedule sets where the useful checkpoints are.** On all three datasets, test AURC is lowest when diverse selection starts early in the first learning-rate phase, and jumps each time the start passes a drop (H2, confirmed).
2. **Right: where each rule starts.** We predicted the start epochs well on CIFAR-10, and the direction of the shift on CIFAR-100 (later) and SVHN (earlier).
3. **Wrong: what that shift means.** We expected the rules' ability to adapt to each dataset to help on CIFAR-100. It does the opposite.
   - On CIFAR-100 the model keeps changing its predictions until late in training, so every rule that uses only predictions waits until epoch 25–75.
   - But the useful checkpoints there are still at epochs 5–12, as on CIFAR-10.
   - So every detection rule loses to the fixed R0 at 10% on CIFAR-100.

   The rules measure when the model *settles*. In these runs, that is not where the useful checkpoints are.
4. **Wrong: diversity adds nothing.** Diverse selection does pick early checkpoints (H3's first part, confirmed). But it beats random picks from the same early window in almost every case. Diversity does contribute, unlike what Phase 1 suggested (that evidence came from augmented validation).
5. **Not foreseen: SPTD with all checkpoints matches or beats SR.** It is at least as good as SR on every dataset, and better in every seed on SVHN (5.1 vs 7.6) and CIFAR-100 (146.7 vs 147.7).
6. **A flaw in our own expectations:** half of H1, and S4, are true by construction (section 2).

## 1. Context: accuracy and training curves

| Dataset | Expected test accuracy | Observed (3 seeds) | Verdict |
|---|---|---|---|
| CIFAR-10 | 88–92% | 89.3–89.6% | confirmed |
| CIFAR-100 | 55–70% | 62.4–62.6% | confirmed |
| SVHN | 94–97% | 95.8–96.0% | confirmed |

| Expectation | Observed | Verdict |
|---|---|---|
| CIFAR-100: change rate above ~10% for most of training | The change rate (2-epoch mean) drops below 10% only at epochs 70–75 | confirmed |
| CIFAR-100: agreement with the final model below ~90% until late | Reaches 90% at epochs 74–75 | confirmed |
| SVHN: change rate below 5% and agreement above 90% within 25 epochs | Epochs 6–9 and 1–2 | confirmed |
| Useful region earlier on SVHN than on CIFAR-10 | Best start: epoch 2–5 on SVHN; 7–20 on CIFAR-10 | confirmed |
| Useful region later or wider on CIFAR-100 (low confidence) | Best start: epoch 7–12, no later than on CIFAR-10; the low region spans about the same epochs | **refuted** |
| Gap between SPTD with k ≤ 10 and SR largest on SVHN (low confidence) | Best k = 10 diverse relative to SR: 1.55× on CIFAR-10, 1.11× on CIFAR-100, 1.19× on SVHN | **refuted** |

The useful region did not move later on CIFAR-100, although its training curves settle much later. This gap between "when the model settles" and "where useful checkpoints are" explains most results below.

## 2. Main hypotheses

**H1. Where diverse selection starts matters more than which rule chose it.** *Partly confirmed; its second half is not a real test.*

- **The curve's shape: confirmed.** The AURC-vs-start curve has the predicted shape on all three datasets:

  | Start epoch | 0 | 2 | 5 | 10 | 20 | 24 | 25 | 30 | 49 | 50 | 60 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | CIFAR-10, k = 3 | 69.1 | 49.4 | 48.5 | 46.9 | 48.0 | 52.9 | 54.4 | 56.0 | 59.9 | 64.8 | 68.4 |
  | CIFAR-100, k = 3 | 246.6 | 215.3 | 211.3 | 209.9 | 214.8 | 221.8 | 232.9 | 250.7 | 269.0 | 282.2 | 299.0 |
  | SVHN, k = 3 | 22.7 | 13.2 | 14.3 | 14.8 | 16.3 | 16.7 | 17.8 | 18.1 | 20.1 | 21.0 | 22.6 |

  It is worst at start 0, has a minimum early in the first learning-rate phase, and rises at each drop.
- **"A rule's AURC is explained by its start": not a real test.** Diverse selection is a deterministic function of its start, so two rules with the same start give identical picks. For example, R4 ≥ 70% and R5 ≥ 95% both start at epoch 25 on CIFAR-100, and both score 238.6. This half of H1 (and S4) could not have failed, and we should have seen that when writing it. The useful content of H1 is the shape of the curve, which is confirmed.

**H2. The first learning-rate drop marks the end of the useful region, not its start.** *Confirmed.*

- On every dataset and every k, starting at epoch 25 (R6) is worse than R0 at 10% in all seeds:

  | Dataset | R6 | R0 10% |
  |---|---|---|
  | CIFAR-10, k = 3 | 54.4 | 46.9 |
  | CIFAR-100, k = 3 | 232.9 | 209.9 |
  | SVHN, k = 3 | 17.8 | 14.8 |
- The curve steps up at 25 and again at 50 on all three datasets.

**H3. Diverse selection ≈ the earliest checkpoints after the start.** *Partly confirmed: the location is right, the equivalence is wrong.*

- **Where the picks fall: confirmed.** In 100% of runs, rules and k, diverse selection picked the second-to-last checkpoint. The other k − 1 picks fell within 25 epochs of the start in 93–100% of cases, and the first pick was within 2 epochs of the start in 84–98% of cases.
- **Beats picks spread over all checkpoints after the start: confirmed.** Diverse selection beats random picks after the start in all seeds for 22–23 of 23 rules on CIFAR-10 and SVHN and all 21 on CIFAR-100, at every k.
- **Ties with random picks from the same 25-epoch window: refuted.** Diverse selection beats that window control in all seeds for most rules:

  | Dataset | k = 3 | k = 5 | k = 10 |
  |---|---|---|---|
  | CIFAR-10 | 21 of 23 | 20 of 23 | 15 of 23 |
  | CIFAR-100 | 20 of 21 | 20 of 21 | 20 of 21 |
  | SVHN | 22 of 23 | 20 of 23 | 15 of 23 |

  Mean gap at k = 3: +3.7 on CIFAR-10, +12.4 on CIFAR-100, +1.2 on SVHN. (Counts and gaps cover the rules that start in every seed; on CIFAR-100, R1 m=2 < 5% starts in one seed only and was wrongly counted at first.)
- **Where it loses:** only for starts at epochs 0–5 (R0 0%, R0 5%, R2 < 50%, R4 ≥ 70%). There, diverse selection's preference for the earliest checkpoints picks near-random ones, while random picks spread over the window.
- **What this means:** in these runs, diversity contributes something beyond "pick early checkpoints", as long as the start is not in the first few epochs. Phase 1's opposite reading came from augmented validation predictions. Task 4.11 has to find out *what* diverse selection picks that random picks don't.

**H4. Rules using only predictions do as well as R5 (labels).** *Partly confirmed.*

- On CIFAR-10 and SVHN, the best rule using only predictions ties with the best R5 setting.
- On CIFAR-100, every rule using only predictions is worse than R5 ≥ 90% in all seeds: the best of them is R4 ≥ 70% at 238.6, against R5 ≥ 90% at 214.5 (k = 3). R5 is relative to the final accuracy, which lets it start early (epoch 17) where the others start at epoch 25 or later.

**H5. No rule clearly beats R0 at 10% on CIFAR-10; any gain shows on CIFAR-100 or SVHN.** *Partly confirmed.*

| Dataset | Rules better than R0 10% in all seeds | Size of the gain |
|---|---|---|
| CIFAR-10 | none, at any k | — (confirmed) |
| SVHN | a few, mostly at k = 3: R1 m=2 < 10% and < 15%, R1 m=3 < 15% and < 20%, R2 < 50%, R5 ≥ 90% | at most 1.3 (14.8 → 13.5) |
| CIFAR-100 | none; every rule except R0 is worse at k = 3 and k = 5 | — (opposite of what we hoped) |

## 3. Where each rule starts

Start epochs per seed (42 / 43 / 44). Ranges are from `expectations.md`.

| Rule | CIFAR-10 expected | CIFAR-10 observed | CIFAR-100 (expected: later than CIFAR-10) | SVHN (expected: earlier than CIFAR-10) | Verdict |
|---|---|---|---|---|---|
| R1 m=2, < 20% | 4–12 | 6 / 7 / 7 | 50 / 39 / 50 | 2 / 2 / 2 | confirmed |
| R1 m=2, < 15% | 10–20 | 13 / 11 / 10 | 51 / 51 / 52 | 2 / 2 / 2 | confirmed |
| R1 m=2, < 10% | 24–30 | 26 / 26 / 26 | 75 / 70 / 71 (expected "likely never") | 3 / 3 / 3 | partly (CIFAR-100 triggered) |
| R1 m=2, < 5% | 50–60 | 52 / 52 / 52 | 94 / never / never (expected never) | 7 / 6 / 9 (expected before 25) | partly (1 CIFAR-100 seed triggered) |
| R1 m=3, < 20% | 4–12 | 7 / 7 / 7 | 51 / 50 / 50 | 3 / 3 / 3 | confirmed |
| R1 m=3, < 15% | 10–20 | 14 / 12 / 12 | 52 / 52 / 52 | 3 / 3 / 3 | confirmed |
| R1 m=3, < 10% | 24–30 | 26 / 26 / 26 | 75 / 73 / 72 (expected "likely never") | 3 / 4 / 4 | partly |
| R1 m=3, < 5% | 50–60 | 53 / 53 / 53 | never (expected) | 8 / 8 / 9 | confirmed |
| R1: m=3 at most 1–2 epochs after m=2 | | 0–2 | 0–11 (seed 43, < 20%: 39 vs 50) | 0–1 | partly |
| R2 < 50% of peak | 2–8 | 4 / 4 / 4 | 26 / 25 / 25 | 3 / 3 / 3 | confirmed |
| R2 < 25% of peak | 14–30 | 15 / 13 / 14 | 52 / 52 / 52 | 3 / 4 / 4 | partly (seed 43 at 13) |
| R2 varies less across datasets than R1 | | | | | partly. R2 < 50%: 3–26 vs R1 < 20%: 2–50. R2 < 25% (4–52) is no better than R1 < 15% (2–52) |
| R3 knee | 10–30, spread > 5 | 9 / 13 / 16 (spread 7) | 28 / 28 / 28 | 10 / 6 / 7 | partly (seed 42 at 9, just outside; spread as predicted) |
| R3 within 30 epochs on CIFAR-100 and SVHN | | | 28 | 6–10 | confirmed |
| R4 ≥ 70% | 1–5 | 2 / 2 / 2 | 25 / 25 / 25 | 0 / 0 / 0 | confirmed |
| R4 ≥ 80% | 4–10 | 6 / 6 / 6 | 40 / 38 / 39 | 0 / 0 / 0 | confirmed |
| R4 ≥ 90% | 20–28; CIFAR-100 after 50; SVHN within 10 | 23 / 25 / 23 | 75 / 75 / 74 | 1 / 2 / 2 | confirmed |
| R5 ≥ 90% of final | 5–12 | 7 / 7 / 9 | 17 / 17 / 17 | 1 / 1 / 1 | confirmed |
| R5 ≥ 95% of final | 14–22 | 16 / 16 / 18 | 25 / 25 / 25 | 2 / 2 / 2 | confirmed |
| R5 ≥ 98% of final | 24–30 | 25 / 25 / 25 | 29 / 25 / 42 | 5 / 5 / 7 | confirmed |
| R6 | 25 | 25 | 25 | 25 | confirmed |
| R0 | 0, 5, 10, 20, 30 | as defined | as defined | as defined | confirmed |

**S3** (starts of R1, R2 and R4 vary by at most 3 epochs across seeds): partly. It holds on CIFAR-10 and SVHN. On CIFAR-100 it fails for R1 m=2 < 20% (11 epochs) and R1 < 10% (up to 5). There, the change-rate curve is flat around those thresholds, so small differences between seeds move the crossing a lot.

## 4. How well each rule does

Each cell is the mean test AURC at k = 3 / 5 / 10, with the verdict against R0 at 10% in brackets: + better in all seeds, − worse in all seeds, = otherwise. The expectations were stated for CIFAR-10 unless noted.

| Rule | Expectation | CIFAR-10 | CIFAR-100 | SVHN | Verdict |
|---|---|---|---|---|---|
| R0 0% | clearly worst R0 setting | 69.1 / 51.8 / 41.4 (− − −) | 246.6 (−) | 22.7 (−) | confirmed |
| R0 5%, 10% | best R0 settings | 48.5 / 38.9 / 33.0; 46.9 / 37.7 / 30.2 | 211.3; 209.9 | 14.3; 14.8 | partly: on CIFAR-10, 20% is as good or better at k = 5 and 10 |
| R0 20% | slightly worse than 10% | 48.0 / 36.4 / 28.6 (= = =) | 214.8 (−) | 16.3 (−) | partly: tie on CIFAR-10, worse on the others |
| R0 30% | worse than 20% (H2) | 56.0 / 44.7 / 35.8 | 250.7 | 18.1 | confirmed |
| R0: best fraction differs across datasets, lower on SVHN than CIFAR-100 | | best start 7–20 | 7–12 | 2–5 | confirmed (direction), though CIFAR-10 and CIFAR-100 overlap |
| R1 < 15%, < 20% | tie with R0 10% | m=2: (= = =) and (= = −); m=3: (− = =) and (= = −) | all − | (+ + =), (= + =), (+ = =), (+ = =) | partly |
| R1 < 10%, < 5% | worse than R0 10% | all − | all − | mostly = | confirmed on CIFAR-10 |
| R2 < 25%, < 50% | tie with R0 10% | (= = =) and (= = −) | all − | (= = =) and (+ = =) | partly |
| R3 knee | slightly worse on average (low confidence) | 47.7 / 38.3 / 29.8 (= = =) | all − | (= = −) | refuted on CIFAR-10 (tie) |
| R4 ≥ 70%, ≥ 80% | tie with or beat R0 10% | (− − −) and (= = −) | all − | (= = −) | refuted for ≥ 70%, partly for ≥ 80% |
| R4 ≥ 90% | worse than R0 10% | 52.4 / 41.6 / 33.5 (− − −) | all − | (= + =) | confirmed on CIFAR-10 |
| R4 ≥ 80% most reliable on CIFAR-10 (low confidence) | | R5 ≥ 95% and R0 20% are lower | | | refuted |
| R5 ≥ 90% | tie | (= = −) | (− − =) | (+ = =) | confirmed at k = 3 and 5 |
| R5 ≥ 95% | tie or slightly worse | 47.2 / 36.4 / 29.0 (= = =) | all − | (= + =) | confirmed |
| R5 ≥ 98% | worse | (− − −) | all − | all = | confirmed on CIFAR-10 |
| R6 | worse than R0 10% everywhere | (− − −) | (− − −) | (− − −) | confirmed |

**Why R4 ≥ 70% failed on CIFAR-10:** it starts at epoch 2, slightly too early. There, diverse selection's preference for the earliest checkpoints picks near-random ones (section 2, H3).

## 5. The study as a whole

| # | Expectation | Observed | Verdict |
|---|---|---|---|
| S1 | Differences between starts shrink as k grows; best–worst gap over starts 0–30 on CIFAR-10 about 20 at k = 3 and under 10 at k = 10 | Gap shrinks with k on every dataset (CIFAR-10: 23.1, 15.4, 12.9), but is 12.9 at k = 10, not under 10. Relative to the AURC itself it doesn't shrink on CIFAR-10 (50%, 42%, 45%) | partly |
| S2 | The setting chosen on validation is within 10% of the rule's best setting on test in ≥ 2/3 of cases | 100% of 45 cases; median excess 0–0.6%, max 5.1% | confirmed |
| S3 | Starts of R1, R2, R4 vary by ≤ 3 epochs across seeds | See section 3 | partly |
| S4 | Rules with similar starts have similar AURC | True by construction (section 2, H1) | not a real test |
| S5 | Best rule overall: R4 ≥ 80% or R2 < 50%; R0 10% close behind | Mean rank over datasets and k: R5 ≥ 95% (4.2), R0 10% (6.2), R0 5% (6.7), R5 ≥ 90% (7.7), R1 m=2 < 20% (7.9); R2 < 50% 9.6; R4 ≥ 80% lower | refuted (R0 10% being close is right) |
| S6 | Diverse beats evenly spaced picks over the whole run at k = 3 on every dataset | Better in every seed on every dataset (for example CIFAR-10: 45.2–48.1 vs 69.4–73.7) | confirmed |

**Reference rows** (expectations section 3):

| | CIFAR-10 | CIFAR-100 | SVHN | Verdict |
|---|---|---|---|---|
| SR beats SPTD with k ≤ 10 (best k = 10 diverse vs SR) | 28.6 vs 18.4 | 163.8 vs 147.7 | 9.1 vs 7.6 | confirmed |
| SPTD with all checkpoints vs SR (per-seed difference) | −0.7, +0.2, −0.3: tie | −1.6, −0.4, −0.9: SPTD better in every seed | −2.5, −2.4, −2.9: SPTD better in every seed (5.1 vs 7.6) | tie on CIFAR-10 confirmed; "unsure" elsewhere, now resolved in SPTD's favour |

## 6. What task 4.11 (deep analysis) has to explain

Each of these comes from a result above, and is an observation about these runs to explain with evidence, not a conclusion yet:

1. **Why the useful region is tied to the first learning-rate phase on every dataset.** CIFAR-100's change rate and agreement settle 3–7 times later than CIFAR-10's, yet its best start is about the same. Compare the curves (`curves.csv`) with the AURC-vs-start curve, and look at the score ties at each start, as in Phase 1's ties analysis.
2. **Why the detection rules adapt in the wrong direction on CIFAR-100.** Hypothesis to test: with 37% of points misclassified at the end, many points keep switching between wrong classes all through training. That keeps the change rate high and agreement low long after the useful checkpoints. Check by splitting the change rate into points the final model gets right and points it gets wrong.
3. **What diverse selection picks that random picks from the same window don't** (H3 refuted). Compare the picks' spacing, their disagreement with the final model, and the number of distinct scores they produce.
4. **Why R5 (relative to final accuracy) starts early enough on CIFAR-100 while R1–R4 don't.** Is accuracy simply a better-behaved curve than the change rate there?
5. **Why SPTD with all checkpoints beats SR on SVHN and CIFAR-100.** A side finding, against the paper's own tables, where SR is computed with float32 ties (Phase 1). Report it carefully, with paired bootstrap intervals (task 4.8).
